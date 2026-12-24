"""CPU test: pictures behind urls, from the request to the prompt (Mistral 5, the server's own code with the mock engine; needs the model's tokenizer files).

  python3 tests/test_media_urls.py [TREE]     TREE: another worktree, whose server is tested instead"""
import base64
import http.server
import io
import os
import struct
import subprocess
import sys
import tempfile
import threading
import types
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
TREE, MODEL = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, ".."), os.environ.get("M5_MODEL", os.path.join(HERE, "..", "models", "Mistral-5-Nano"))
if not os.path.exists(MODEL + "/params.json"):
    print(f"SKIP: no {MODEL}")
    sys.exit(0)
T = tempfile.mkdtemp()
subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", T + "/mock.so", os.path.join(HERE, "mock_engine.c")])
os.environ.update(CUDA_VISIBLE_DEVICES="", QE_WARMUP="0", QE_DIAG_LOG=T + "/d.log", QE_MOCK_LOG=T + "/m.log", QE_MOCK_SCRIPT=T + "/s.txt")
open(T + "/s.txt", "w").write("5,6,7\n")
sys.path.insert(0, os.path.join(TREE, "server"))
nv = types.ModuleType("pynvml")
nv.nvmlInit = lambda: (_ for _ in ()).throw(RuntimeError("NVML disabled in the test"))
sys.modules["pynvml"] = nv
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import app  # noqa: E402
from core.routes_openai import openai_messages  # noqa: E402
from features import vision, vision_mistral as vm  # noqa: E402

tally = [0, 0]


def check(name, ok, got=""):
    tally[0] += bool(ok)
    tally[1] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else ': ' + str(got)[:300]}", flush=True)


vm.MistralVision.encode_pass = lambda self, items: [torch.full(((g[0] // 2) * (g[1] // 2), 3072), .5, dtype=torch.bfloat16) for _, g in items]
a = app.parse_args(["--model", MODEL, "--engine-lib", T + "/mock.so", "--metrics-port", "0", "--stats-file", T + "/s.json", "--max-ctx", "64K", "--vision", "1", "--vision-device", "cpu"])
g = app.Generator(a)
if g.vision is None:  # (the mock engine without the image calls)
    g.vision, g.vision_lock = vm.MistralVision(MODEL, "cpu"), threading.Lock()


def png(k, size=(84, 56), **more):
    b = io.BytesIO()
    Image.new("RGB", size, (k, 1, 1)).save(b, "PNG", **more)
    return b.getvalue()


shows = [101]


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        x = png(shows[0]) * (1 if self.path == "/now.png" else 1000)
        self.send_response(200)
        self.send_header("content-length", str(len(x)))
        self.end_headers()
        self.wfile.write(x if self.path == "/now.png" else x[:len(x) // 2])

    def log_message(self, *a):
        pass


web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
web.daemon_threads = True
threading.Thread(target=web.serve_forever, daemon=True).start()
U = f"http://127.0.0.1:{web.server_port}"


def pictures(messages):
    """the ids of the images' rows in the prompt that the server makes of a request; every request comes as text of its own, as from the network"""
    import json
    ids, *_ = g.prompt(openai_messages(g.known(json.loads(json.dumps(messages)))), None, {}, None, True)
    return [t for t in ids if t >= 1 << 30]


of = lambda *k: [t for x in k for t in vision.content_ids(__import__("hashlib").sha256(png(x)).digest(), 6)]  # noqa: E731
show = lambda url: {"type": "image_url", "image_url": {"url": url}}  # noqa: E731
long = [{"role": "system", "content": "You watch a camera. " * 1000}, {"role": "user", "content": [{"type": "text", "text": "What is on the camera now?"}, show(U + "/now.png")]}]
got = []
for shows[0] in (101, 102, 103):
    got.append(pictures(long) == of(shows[0]))
check("the same request again: the url is read every time", got == [True] * 3, got)
shows[0] = 104
on = long + [{"role": "assistant", "content": "A cat."}, {"role": "user", "content": "And now?"}]
check("the next turn: the picture of the turn before", pictures(on) == of(103))
on = on[:-1] + [{"role": "user", "content": [{"type": "text", "text": "And now?"}, show(U + "/now.png")]}]
check("the url named again behind the reply: the old one stays, the new one is read", pictures(on) == of(103, 104))
shows[0] = 105
check("and that request again: the same for each", pictures(on) == of(103, 105))
tool = long + [{"role": "assistant", "content": None, "tool_calls": [{"id": "abcdefghi", "type": "function", "function": {"name": "look", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "abcdefghi", "content": [show(U + "/now.png")]}]
shows[0] = 106
check("a url in a tool's result is one of now", pictures(tool) == of(103, 106))
try:
    got = pictures([{"role": "user", "content": [show(U + "/half.png")]}])
except Exception as e:  # noqa: BLE001
    got = e
check("a url that breaks off: an error, not half a file", isinstance(got, Exception) and any(w in str(got) for w in ("broke off", "IncompleteRead")), got)


# a note about the side of a picture that only Pillow finds, behind the pixels of a PNG: the prompt has as many rows as the header says
def chunk(t, x):
    return struct.pack(">I", len(x)) + t + x + struct.pack(">I", zlib.crc32(t + x))


ex = Image.Exif()
ex[0x0112] = 6
note = ex.tobytes()
note = note[6:] if note[:6] == b"Exif\0\0" else note
x = png(1, (280, 28))
end = x.rindex(b"IEND") - 4
from features import image_files  # noqa: E402
for name, d, want in (("behind the pixels: as it lies", x[:end] + chunk(b"eXIf", note) + x[end:], (280, 28)), ("in front: turned", png(1, (280, 28), exif=ex), (28, 280))):
    img, size = image_files.open_image(d)
    got = size, image_files.as_seen(img).size
    check(f"a PNG with its note {name}, the header and the pixels agree", got == (want, want), got)
    check("and its request is answered", len(pictures([{"role": "user", "content": [show("data:image/png;base64," + base64.b64encode(d).decode())]}])) == 10)
print(f"{'PASS' if tally[0] == tally[1] else 'FAIL'}: {tally[0]} of {tally[1]}", flush=True)
sys.stdout.flush()
os._exit(tally[0] != tally[1])
