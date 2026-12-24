#!/usr/bin/env python3
"""Images against a running server with --vision 1, any model: real photos (from Python packages on this disk), drawn text, a chart, 1 to 10 images in
a request, all file kinds, tool results, long conversations, broken files, urls, requests side by side. Right answers as X of N; first tokens in ms.

  python3 tests/media_live_test.py PORT [group ...] [--steer NAME]
groups: photos text many kinds tools turns bad beside anthropic size mixed video steer; felt (one image beside writers) and loan (three cards, other programs take their memory) only by name (steer only with --steer; a model without video: it is refused). Exit code 0: every answer is right."""
import base64
import http.server
import importlib.util
import io
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

A = sys.argv[1:]
STEER = A.pop(A.index("--steer") + 1) if "--steer" in A else None
A = [a for a in A if a != "--steer"]
BASE = f"http://127.0.0.1:{A[0]}"
ALL = ["photos", "text", "many", "kinds", "tools", "turns", "bad", "beside", "anthropic", "size", "mixed", "video"] + (["steer"] if STEER else [])  # "first", "felt" and "loan" only by name
GROUPS = A[1:] or ALL
T0, tally, R = time.time(), {}, random.Random(7)
FONT = next((f for f in ("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                         "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf") if os.path.exists(f)), None)


def font(size):
    return ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default(size=size)


def data(im, fmt="PNG", **k):
    b = io.BytesIO()
    im.save(b, fmt, **k)
    return b.getvalue()


def part(raw, mime="image/png"):
    if isinstance(raw, Image.Image):
        raw = data(raw)
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(raw).decode()}}


def words(text, w=640, h=320, size=96, bg="white", fg="black", mode="RGB"):
    im = Image.new(mode, (w, h), bg)
    d = ImageDraw.Draw(im)
    f = font(size)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    d.text(((w - x1 - x0) / 2, (h - y1 - y0) / 2), text, fill=fg, font=f)
    return im


def user(*p):
    return {"role": "user", "content": [x if isinstance(x, dict) else {"type": "text", "text": x} for x in p]}


def ask(msgs, max_tokens=300, **more):
    """{text, reasoning, calls, first (ms), prompt, cached, gaps: longest pause between two pieces (ms)}; stream"""
    body = dict({"model": "m", "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "low", "stream": True,
                 "stream_options": {"include_usage": True}}, **more)
    q = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t, first, last, gap, o = time.time(), 0, 0, 0, {"text": "", "reasoning": "", "calls": []}
    with urllib.request.urlopen(q, timeout=80) as f:
        for l in f:
            if not l.startswith(b"data: ") or b"[DONE]" in l:
                continue
            j = json.loads(l[6:])
            if "error" in j:
                raise RuntimeError(str(j["error"])[:200])
            u = j.get("usage")
            if u:
                o["prompt"], o["cached"] = u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            for c in j.get("choices", []):
                x = c["delta"]
                n = (x.get("content") or "") + (x.get("reasoning_content") or x.get("reasoning") or "")
                o["text"] += x.get("content") or ""
                o["calls"] += [z for z in x.get("tool_calls") or [] if (z.get("function") or {}).get("name")]
                if n or x.get("tool_calls"):
                    now = time.time()
                    first = first or now - t
                    gap = max(gap, now - last) if last else 0
                    last = now
    o.update(first=first * 1e3, gap=gap * 1e3, all=(time.time() - t) * 1e3)
    return o


def check(group, name, ok, note=""):
    t = tally.setdefault(group, [0, 0])
    t[1] += 1
    t[0] += bool(ok)
    print(f"{'ok    ' if ok else 'FAILED'} [{time.time() - T0:4.0f} s] {group}: {name}: {str(note)[:230]}", flush=True)


def case(group, name, msgs, want, **k):
    """want: every one of these words (a tuple: one of them)"""
    try:
        o = ask(msgs, **k)
        low = o["text"].lower().replace(",", "").replace("\u202f", "").replace(" ", "")
        ok = all(any(w.lower().replace(" ", "") in low for w in (x if isinstance(x, tuple) else (x,))) for x in want)
        check(group, name, ok, f"first token {o['first']:.0f} ms, prompt {o.get('prompt')}, cached {o.get('cached')}: {o['text']!r}")
        return o
    except Exception as e:
        check(group, name, False, f"{type(e).__name__}: {e} {e.read()[:200] if hasattr(e, 'read') else ''}")
        return {"text": "", "first": 0, "cached": 0, "prompt": 0}


def refused(group, name, msgs, code=400, word=""):
    try:
        o = ask(msgs, 60)
        check(group, name, False, f"answered instead: {o['text']!r}")
    except urllib.error.HTTPError as e:
        b = e.read().decode()
        check(group, name, e.code == code and word in b, f"HTTP {e.code}: {b}")


def photo(name):
    for pkg, sub in (("skimage", "data"), ("ultralytics", "assets")):
        s = importlib.util.find_spec(pkg)
        p = s and os.path.join(os.path.dirname(s.origin), sub, name)
        if p and os.path.exists(p):
            return open(p, "rb").read()
    return None


READ = "What is written in this image? Answer with just that."


def g_first():
    """By name, as the first group: the first image after QUIET seconds in which nobody asked for anything (Mistral 5 reads the encoder's weights then); three more of the size, which find
    blocks of the weights on the cards"""
    time.sleep(float(os.environ.get("QUIET", 16)))
    for i, w in enumerate(("QUARTZ 11", "BADGER 22", "TUNDRA 33", "FALCON 44")):
        case("first", f"new image {i + 1} of 1024 x 768 after a quiet start", [user(part(words(w, 1024, 768, 120)), READ)], [w.replace(" ", "")])


def g_photos():
    for f, q, want in (("astronaut.png", "Who or what is in this photo? One sentence.", [("astronaut", "space suit", "spacesuit")]),
                       ("coffee.png", "What is in this photo? One sentence.", [("coffee", "espresso", "tea")]),
                       ("chelsea.png", "Which animal is this? One word.", ["cat"]),
                       ("rocket.jpg", "What is in this photo? One sentence.", [("rocket", "launch")]),
                       ("coins.png", "What are the objects in this photo? One word.", ["coin"]),
                       ("bus.jpg", "Which vehicle is in this photo, and which colour has it mostly? A few words.", ["bus"]),
                       ("motorcycle_left.png", "Which vehicle is in this photo? One word.", [("motorcycle", "motorbike")])):
        d = photo(f)
        if d:
            case("photos", f, [user(part(d, "image/jpeg" if f.endswith("jpg") else "image/png"), q)], want)


def bars():
    im = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(im)
    d.text((250, 15), "Sales per region, thousand units", fill="black", font=font(24))
    for i, (n, v, c) in enumerate((("North", 42, "#4477aa"), ("East", 87, "#ee6677"), ("South", 23, "#228833"), ("West", 61, "#ccbb44"))):
        d.rectangle((90 + i * 200, 540 - v * 5, 210 + i * 200, 540), fill=c)
        d.text((115 + i * 200, 548), n, fill="black", font=font(24))
        d.text((130 + i * 200, 508 - v * 5), str(v), fill="black", font=font(24))
    return im


def g_text():
    case("text", "a word and a number", [user(part(words("ZEBRA 47")), READ)], ["ZEBRA47"])
    case("text", "chart: the highest bar and its value", [user(part(bars()), "Which region sold most, and how many thousand units? Answer: region, number.")], ["East", "87"])
    case("text", "chart: the sum of two bars", [user(part(bars()), "How many thousand units did North and South sell together? Answer with the number only.")], ["65"])
    im = Image.new("RGB", (1400, 900), (30, 30, 34))
    d = ImageDraw.Draw(im)
    lines = ["$ pytest -q tests/test_orders.py", "FAILED tests/test_orders.py::test_refund - AssertionError: 118 != 120", "E   assert total == 120", "2 failed, 37 passed in 4.81s"]
    for i, l in enumerate(lines):
        d.text((30, 40 + 34 * i), l, fill=(220, 220, 220), font=font(20))
    case("text", "a screenshot of a terminal", [user(part(im), "Which test failed, and how many passed? Answer: test name, number.")], ["test_refund", "37"])


NAMES = ["TIGER", "MANGO", "PLUTO", "VIOLIN", "CACTUS", "HAMMER", "ORCHID", "PENGUIN", "SATURN", "WALNUT"]


def g_many():
    for n in (2, 5, 10):
        p = []
        for i in range(n):
            p += [f"Image {i + 1}:", part(words(f"{NAMES[i]} {11 * (i + 1) + n}", bg=(255, 250 - 12 * i, 230)))]
        o = case("many", f"{n} images in one request, in order", [user(*p, "List what is written in each image, in order, separated by commas.")], [f"{NAMES[i]}{11 * (i + 1) + n}" for i in range(n)])
        low = o["text"].upper()
        at = [low.find(x) for x in NAMES[:n]]
        check("many", f"{n} images: the order", at == sorted(at) and min(at) >= 0, at)
    same = part(words("KIWI 5"))
    case("many", "the same image twice", [user("Image 1:", same, "Image 2:", same, "Are the two images the same? What is written in them?")], ["KIWI", ("same", "identical", "yes", "both")])


def g_kinds():
    t = lambda s, **k: words(s, 420, 200, 64, **k)  # noqa: E731
    ex = Image.Exif()
    ex[0x0112] = 6  # to be seen turned by 90 degrees to the right
    clear = words("ROSE 12", 420, 200, 64, bg=(0, 0, 0, 0), fg=(0, 0, 0, 255), mode="RGBA")
    grey = t("LILY 90").convert("L")
    import numpy as np
    g16 = Image.fromarray(np.asarray(grey).astype(np.uint16) * 257)
    for name, raw, mime, want in (("JPEG", data(t("LEMON 71"), "JPEG", quality=85), "image/jpeg", "LEMON71"), ("WebP", data(t("ONION 38"), "WEBP"), "image/webp", "ONION38"),
                                  ("PNG with a transparent background", data(clear), "image/png", "ROSE12"), ("GIF", data(t("PEACH 64"), "GIF"), "image/gif", "PEACH64"),
                                  ("grey PNG, 16 bits", data(g16), "image/png", "LILY90"), ("CMYK JPEG", data(t("OLIVE 25").convert("CMYK"), "JPEG"), "image/jpeg", "OLIVE25"),
                                  ("photo of a phone, stored turned", data(t("MAPLE 83").transpose(Image.Transpose.ROTATE_90), "JPEG", exif=ex), "image/jpeg", "MAPLE83"),
                                  ("BMP", data(t("BIRCH 56"), "BMP"), "image/bmp", "BIRCH56")):
        case("kinds", name, [user(part(raw, mime), READ)], [want])


def g_size():
    # (Mistral 5 reads the red square of 8 x 8 as "White": the model's own answer, the vendor's processor gives the same pixels and ids, 12 of 12 pictures)
    case("size", "8 x 8 pixels, one colour", [user(part(Image.new("RGB", (8, 8), (230, 20, 20))), "Which colour is this? One word.")], ["red"])
    case("size", "6000 x 4000 JPEG", [user(part(data(words("GALAXY 2048", 6000, 4000, 760), "JPEG"), "image/jpeg"), READ)], ["GALAXY2048"])
    case("size", "2600 x 90, a line", [user(part(words("the quick brown fox 5519", 2600, 90, 64)), READ)], ["5519"])
    case("size", "the largest square", [user(part(words("HARBOR 77", 1540, 1540, 230)), READ)], ["HARBOR77"])


TOOL = [{"type": "function", "function": {"name": "screenshot", "description": "Takes a screenshot of the page", "parameters": {"type": "object", "properties": {"page": {"type": "string"}}, "required": ["page"]}}}]


def g_tools():
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "screenshot", "arguments": "{\"page\": \"login\"}"}}]}
    q = {"role": "user", "content": "Take a screenshot of the login page and tell me the error code on it."}
    res = {"role": "tool", "tool_call_id": "c1", "name": "screenshot", "content": [{"type": "text", "text": "Screenshot:"}, part(words("Login failed: E4417", 900, 300, 60))]}
    case("tools", "an image as the result of a tool", [q, call, res], ["4417"], tools=TOOL)
    try:
        o = ask([user(part(words("page: checkout", 700, 200, 60)), "Take a screenshot of the page that is named in the image, with the tool.")], tools=TOOL)
        check("tools", "an image leads to a call", o["calls"] and o["calls"][0]["function"]["name"] == "screenshot", o["calls"] or o["text"])
    except Exception as e:
        check("tools", "an image leads to a call", False, e)


def g_turns():
    long_ = "Notes of the project. " + " ".join(f"Item {i}: value {R.randrange(1000)}." for i in range(900))
    m = [{"role": "system", "content": long_}, user(part(words("COBALT 31")), READ)]
    a = case("turns", "turn 1, an image behind a long text", m, ["COBALT31"])
    m += [{"role": "assistant", "content": a["text"]}, {"role": "user", "content": "Double the number in the image. Only the number."}]
    b = case("turns", "turn 2, the old image", m, ["62"])
    check("turns", "turn 2 takes the image from the cache", b.get("prompt", 0) - b.get("cached", 0) < 120, f"{b.get('cached')} of {b.get('prompt')} tokens cached")
    m += [{"role": "assistant", "content": b["text"]}, user("And here?", part(words("INDIGO 8")), "What is written in this one?")]
    c = case("turns", "turn 3, a new image behind it", m, ["INDIGO8"])
    m += [{"role": "assistant", "content": c["text"]}, {"role": "user", "content": "Write both words from the two images, in order."}]
    case("turns", "turn 4, both", m, ["COBALT", "INDIGO"])


def g_bad():
    good = part(words("FINE 1"))
    refused("bad", "no picture at all", [user(part(b"hello, no picture"), READ)])
    refused("bad", "a PNG cut in half", [user(part(data(words("CUT 1"))[:900]), READ)])
    refused("bad", "the third of four images is broken", [user(good, good, part(b"\x89PNG broken"), good, READ)])
    refused("bad", "base64 that is none", [user({"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@@"}}, READ)])

    shows = ["BEFORE 3"]

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.path in ("/a.png", "/now.png")
            b = data(words("COMET 19" if self.path == "/a.png" else shows[0]))
            self.send_response(200 if ok else 404)
            self.end_headers()
            self.wfile.write(b if ok else b"")

        def log_message(self, *a):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    u = f"http://127.0.0.1:{s.server_port}"
    case("bad", "a url", [user({"type": "image_url", "image_url": {"url": u + "/a.png"}}, READ)], ["COMET19"])
    refused("bad", "a url that is not there", [user({"type": "image_url", "image_url": {"url": u + "/b.png"}}, READ)])
    now = {"type": "image_url", "image_url": {"url": u + "/now.png"}}
    more = {"role": "user", "content": "Read the picture above once more: all of its text, nothing else."}
    long_ = [{"role": "system", "content": "You read signs. " * 1500}, user(now, READ)]  # (from 16 KB of text a conversation is kept: core/history.py)
    a = case("bad", "a url whose picture will change", [user(now, READ)], ["BEFORE3"])
    b = case("bad", "the same in a long conversation", long_, ["BEFORE3"])
    shows[0] = "LATER 8"
    case("bad", "it shows something else now: the long conversation keeps its picture", long_ + [{"role": "assistant", "content": b["text"]}, more], ["BEFORE3"])
    case("bad", "a short one reads the url with every turn", [user(now, READ), {"role": "assistant", "content": a["text"]}, more], ["LATER8"])
    case("bad", "the first long request sent again gets the one of now", long_, ["LATER8"])
    case("bad", "after all that an image is read", [user(good, READ)], ["FINE1"])


class Writer(threading.Thread):
    """A reply that counts from `first` until stop(): so it is still being written when the prompts of the images are computed (one that ends before says nothing about them)"""

    def __init__(self, first):
        super().__init__()
        self.first, self.halt, self.text, self.times, self.error = first, threading.Event(), "", [], None
        self.start()

    def run(self):
        try:
            body = {"model": "m", "messages": [{"role": "user", "content": f"Write all numbers from {self.first} to {self.first + 2000}, separated by commas, nothing else. Do not stop before the end."}],
                    "max_tokens": 9000, "temperature": 0, "reasoning_effort": "low", "stream": True}
            q = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=80) as f:
                for l in f:
                    if self.halt.is_set():
                        return
                    if l.startswith(b"data: {"):
                        x = (json.loads(l[6:]).get("choices") or [{}])[0].get("delta") or {}
                        if x.get("content"):
                            self.text += x["content"]
                            self.times.append(time.time())
            self.error = "it ended by itself"
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def stop(self):
        self.halt.set()
        self.join(20)

    def gap(self, a, b):
        """the longest time without a new piece between a and b, ms"""
        x = [a, *[y for y in self.times if a < y < b], b]
        return max(v - u for u, v in zip(x, x[1:])) * 1e3

    def rate(self, a, b):
        return sum(a < y < b for y in self.times) / (b - a)

    def right(self):
        n = [int(x) for x in self.text.replace(" ", "").replace("\n", "").split(",")[:-1]]
        return self.error is None and len(n) > 20 and n == list(range(self.first, self.first + len(n)))


def writers_and_images(group, label, writers, images, side=(1200, 800)):
    """New images at once beside writers that write until the last one is answered. (longest gap of a writer ms, first tokens of the images ms, pieces a second before / meanwhile)"""
    w = [Writer(1000 * (k + 1) + 3000 * random.Random(label).randrange(3)) for k in range(writers)]
    while any(len(x.times) < 40 and x.is_alive() for x in w):
        time.sleep(0.02)
    out, a = {}, time.time()
    before = w[0].rate(a - 0.25, a)
    names = [f"{NAMES[(k + len(label) * 3) % len(NAMES)]} {random.Random(label + str(k)).randrange(100, 999)}" for k in range(images)]
    im = [threading.Thread(target=lambda k=k: out.__setitem__(k, ask([user(part(words(names[k], *side, 130)), READ)]))) for k in range(images)]
    [x.start() for x in im]
    [x.join() for x in im]
    b = time.time()
    gap, rate = max(x.gap(a, b) for x in w), w[0].rate(a, b)
    [x.stop() for x in w]
    check(group, label, len(out) == images and all(names[k].replace(" ", "") in out[k]["text"].upper().replace(" ", "") for k in out) and all(x.right() for x in w),
          f"{[out[k]['text'] for k in sorted(out)]!r}, writers {[x.error or 'right' if x.right() else x.text[-60:] for x in w]}")
    return gap, sorted(o["first"] for o in out.values()), before, rate


def g_beside(rounds=3):
    """Four new images at once beside two writers"""
    r = [writers_and_images("beside", f"round {k + 1}: four images beside two writers", 2, 4) for k in range(rounds)]
    print(f"       beside: longest gap of a writer {', '.join(f'{x[0]:.0f}' for x in r)} ms; first tokens of the images {min(x[1][0] for x in r):.0f} to {max(x[1][-1] for x in r):.0f} ms; "
          f"pieces a second of a writer before / meanwhile {', '.join(f'{x[2]:.0f} / {x[3]:.0f}' for x in r)}", flush=True)


def g_felt():
    """One new image beside one and beside two writers, three times each"""
    for writers in (1, 2):
        r = [writers_and_images("felt", f"{writers} writer(s), round {k + 1}", writers, 1) for k in range(3)]
        print(f"       felt: {writers} writer(s) and one new image of 1200 x 800: longest gap of a writer {', '.join(f'{x[0]:.0f}' for x in r)} ms; first token of the image "
              f"{', '.join(f'{x[1][0]:.0f}' for x in r)} ms; pieces a second of a writer before / meanwhile {', '.join(f'{x[2]:.0f} / {x[3]:.0f}' for x in r)}", flush=True)


HOG = """import sys, torch
card, left = int(sys.argv[1]), int(sys.argv[2]) << 20
torch.zeros(1, device=f"cuda:{card}")
keep = [torch.empty(max(1, torch.cuda.mem_get_info(card)[0] - left), dtype=torch.uint8, device=f"cuda:{card}")]
print(torch.cuda.mem_get_info(card)[0] >> 20, flush=True)
sys.stdin.read()
"""


def g_loan():
    """Another program takes the memory beside the pool: on card 1, then on all three. The largest image is right or refused with words, the replies beside it go on"""
    import subprocess
    for n, cards in enumerate(((1,), (0, 1, 2))):
        hogs = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", HOG, str(c), "560"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for c in cards]
        try:
            free = [h.stdout.readline().strip() for h in hogs]
            w = [Writer(1000), Writer(4000)]
            while any(len(x.times) < 40 and x.is_alive() for x in w):
                time.sleep(0.02)
            a = time.time()
            im = words(f"HARBOR 7{n}", 1540, 1540, 200)
            try:
                o = ask([user(part(im), READ)])
                right, said = f"HARBOR7{n}" in o["text"].upper().replace(" ", ""), f"first token {o['first']:.0f} ms: {o['text']!r}"
            except urllib.error.HTTPError as e:
                said = f"HTTP {e.code}: {e.read()[:160]}"
                right = e.code == 503 and "image" in said
            b = time.time()
            gap = max(x.gap(a, b) for x in w)
            [x.stop() for x in w]
            check("loan", f"card(s) {cards} with {'/'.join(free)} MiB free, the largest image", right, said)
            check("loan", "the two replies beside it", all(x.right() for x in w), f"longest gap {gap:.0f} ms, {[x.error or x.text[-30:] for x in w]}")
        finally:
            for h in hogs:
                h.stdin.close()
            for h in hogs:
                h.wait(20)
    o = ask([user(part(words("AFTER 5")), READ)])
    check("loan", "afterwards an image is read", "AFTER5" in o["text"].upper().replace(" ", ""), f"first token {o['first']:.0f} ms: {o['text']!r}")


def claude(msgs, **more):
    body = dict({"model": "m", "messages": msgs, "max_tokens": 300, "temperature": 0}, **more)
    q = urllib.request.Request(BASE + "/v1/messages", json.dumps(body).encode(), {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(q, timeout=80) as f:
        raw = f.read().decode()
    if not body.get("stream"):
        return "".join(b.get("text", "") for b in json.loads(raw)["content"])
    return "".join(json.loads(l[6:]).get("delta", {}).get("text", "") for l in raw.splitlines() if l.startswith("data: "))


def g_anthropic():
    src = lambda im: {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(data(im)).decode()}}  # noqa: E731
    q = [{"role": "user", "content": [src(words("AMBER 52")), {"type": "text", "text": READ}]}]
    tool = [{"role": "user", "content": "Read the file sign.png and tell me what is written there."},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "sign.png"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [src(words("EXIT 300"))]}]}]
    td = [{"name": "Read", "description": "Reads a file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}}}]
    for name, m, want, k in (("an image", q, "AMBER52", {}), ("an image, streamed", q, "AMBER52", {"stream": True}), ("an image in a tool result, as Claude Code sends it", tool, "300", {"tools": td})):
        try:
            a = claude(m, **k)
            check("anthropic", name, want in a.upper().replace(" ", ""), a)
        except Exception as e:
            check("anthropic", name, False, f"{e} {e.read()[:200] if hasattr(e, 'read') else ''}")


def g_mixed():
    """Images together with what else a request can ask for"""
    schema = {"type": "object", "properties": {"region": {"type": "string"}, "value": {"type": "integer"}}, "required": ["region", "value"], "additionalProperties": False}
    o = case("mixed", "an image and a JSON schema", [user(part(bars()), "Which region sold most? Answer as JSON.")], ["East", "87"],
             response_format={"type": "json_schema", "json_schema": {"name": "best", "schema": schema}})
    try:
        ok = json.loads(o["text"]) == {"region": "East", "value": 87}
    except ValueError:
        ok = False
    check("mixed", "the JSON is that of the schema", ok, o["text"])
    try:
        o = ask([user(part(words("page: basket", 700, 200, 60)), "What do you see?")], tools=TOOL, tool_choice={"type": "function", "function": {"name": "screenshot"}})
        check("mixed", "an image and a tool that must be called", o["calls"] and o["calls"][0]["function"]["name"] == "screenshot", o["calls"] or o["text"])
    except Exception as e:
        check("mixed", "an image and a tool that must be called", False, e)
    case("mixed", "an image, thinking high", [user(part(bars()), "Add the values of all four bars. Only the number.")], ["213"], reasoning_effort="high", max_tokens=1500)
    if FONT:  # (Pillow's own font has no Polish letters: it draws boxes, and "XXXX" is a fair answer to that)
        case("mixed", "Polish letters", [user(part(words("ŻÓŁĆ 15")), "Co jest napisane na obrazku? Odpowiedz tylko tym.")], [("ŻÓŁĆ15", "żółć 15")])
    case("mixed", "a system prompt and an image", [{"role": "system", "content": "Answer every question in capital letters, with the word DONE at the end."}, user(part(words("lamp 9")), READ)], ["LAMP9", "DONE"])
    case("mixed", "sampled, as an agent asks", [user(part(words("TURBINE 58")), READ)], ["TURBINE58"], temperature=1.0)


def film(pictures, rate=10):
    """mp4 of pictures (one a frame)"""
    import cv2
    import numpy as np
    import tempfile
    p = tempfile.mktemp(suffix=".mp4")
    w, h = pictures[0].size
    o = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
    for im in pictures:
        o.write(np.asarray(im)[..., ::-1])
    o.release()
    b = open(p, "rb").read()
    os.remove(p)
    return {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(b).decode()}}


def g_video():
    with urllib.request.urlopen(BASE + "/v1/models") as f:
        can = '"video"' in f.read().decode()
    if not can:
        refused("video", "the model takes none: refused, with words", [user({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}, "What is this?")], word="video input is not supported")
        return
    three = [words(w, 640, 360, 96, bg=c) for w, c in (("APPLE", "#ffe0e0"), ("RIVER", "#e0e0ff"), ("STONE", "#e0ffe0"))]
    v = film([im for im in three for _ in range(20)])
    m = [user(v, "Which words are shown in this video, in order? Only the words.")]
    a = case("video", "three words, 2 seconds each", m, ["APPLE", "RIVER", "STONE"])
    at = [a["text"].upper().find(x) for x in ("APPLE", "RIVER", "STONE")]
    check("video", "their order", at == sorted(at) and min(at) >= 0, at)
    m += [{"role": "assistant", "content": a["text"]}, {"role": "user", "content": "Which word is shown at second 3? One word."}]
    b = case("video", "the next turn: what is shown at second 3", m, ["RIVER"])
    check("video", "the next turn takes the video from the cache", b.get("prompt", 0) - b.get("cached", 0) < 150, f"{b.get('cached')} of {b.get('prompt')}")

    def ball(i, n, w=640, h=360):
        im = Image.new("RGB", (w, h), "white")
        x = 40 + (w - 120) * i // (n - 1)
        ImageDraw.Draw(im).ellipse((x, h // 2 - 40, x + 80, h // 2 + 40), fill=(220, 30, 30))
        return im
    case("video", "a ball that moves", [user(film([ball(i, 40) for i in range(40)]), "In which direction does the ball move: left to right, or right to left?")], [("left to right", "from left to")])
    case("video", "the same backwards", [user(film([ball(39 - i, 40) for i in range(40)]), "In which direction does the ball move: left to right, or right to left?")], [("right to left", "from right to")])
    turn = [Image.new("RGB", (320, 320), (30, 30, 220) if i < 60 else (220, 30, 30)) for i in range(100)]
    case("video", "when the colour changes", [user(film(turn), "At which second does the background change from blue to red? Only the number.")], [("6", "six")])
    case("video", "a video and an image", [user(v, part(words("CLOUD 4")), "Which word comes last in the video, and what is written in the image?")], ["STONE", "CLOUD4"])
    long_ = [words(f"PAGE {i}", 1280, 720, 150) for i in range(1, 11)]
    case("video", "a minute, 1280 x 720", [user(film([im for im in long_ for _ in range(12)], 2), "Which page is shown last? Only its number.")], ["10"], max_tokens=600)
    order = film([words(w, 640, 360, 96) for w in ("GREEN 1", "WHITE 2", "BLACK 3", "BROWN 4") for _ in range(20)])
    w = [Writer(1000), Writer(4000)]
    while any(len(x.times) < 40 and x.is_alive() for x in w):
        time.sleep(0.02)
    a = time.time()
    case("video", "beside two writers: what comes before BLACK 3", [user(order, "Which words are shown directly before BLACK 3? Only the words.")], ["WHITE2"])
    b = time.time()
    gap = max(x.gap(a, b) for x in w)
    [x.stop() for x in w]
    check("video", "the two writers", all(x.right() for x in w), f"longest gap {gap:.0f} ms, {[x.error or x.text[-30:] for x in w]}")


def g_steer():
    m = [user(part(words("CORAL 66")), READ)]
    for name, k in (("steering on, an image", {"steering": STEER}), ("steering off, the same image", {"steering": False})):
        case("steer", name, m, ["CORAL66"], **k)


for g in GROUPS:
    if g in ALL + ["first", "felt", "loan"]:
        globals()["g_" + g]()
bad = 0
for g, (ok, n) in tally.items():
    print(f"{g}: {ok} of {n}")
    bad += n - ok
print(f"media: {sum(t[0] for t in tally.values())} of {sum(t[1] for t in tally.values())} right, {time.time() - T0:.0f} s")
sys.exit(1 if bad else 0)
