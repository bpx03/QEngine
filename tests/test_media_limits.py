"""CPU test: a picture, a video or a url of a request holds nobody else for long, and what is remembered of them stays small.   python3 tests/test_media_limits.py"""
import http.server
import io
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from features import image_files, video, vision_glimmer, vision_input  # noqa: E402

tally = [0, 0]


def check(name, ok, got=""):
    tally[0] += bool(ok)
    tally[1] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else ': ' + str(got)[:300]}", flush=True)


def why(f):
    """(the error or what f gave, seconds)"""
    t = time.monotonic()
    try:
        return f(), time.monotonic() - t
    except Exception as e:  # noqa: BLE001
        return e, time.monotonic() - t


# ---- the time a video may take to decode
d = tempfile.mkdtemp()
p = os.path.join(d, "still.avi")
import cv2 as real_cv  # noqa: E402
w = real_cv.VideoWriter(p, real_cv.VideoWriter_fourcc(*"MJPG"), 30, (1920, 1080))
for i in range(300):
    w.write(np.full((1080, 1920, 3), i % 200, np.uint8))
w.release()
data = open(p, "rb").read()


def all_frames():
    with video.open_video(data) as c:
        return len(list(c.frames([0, c.total - 1])))


for way in ("OpenCV", "ffmpeg"):
    if way == "ffmpeg":
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            print("skip: no ffmpeg")
            continue
        sys.modules["cv2"] = None
    video.MAX_S = 180.0
    r, s = why(all_frames)
    check(f"{way}: 300 frames of 1920 x 1080 are read", r == 2, r)
    video.MAX_S = s / 4
    r, t = why(all_frames)
    check(f"{way}: more time than allowed: refused, not cut short", isinstance(r, ValueError) and "decoding this video takes more than" in str(r) and t < 1.5 * s + 1, (r, t, s))
video.MAX_S = 180.0
sys.modules["cv2"] = real_cv
shutil.rmtree(d)

# ---- pictures do not wait for videos
v = vision_glimmer.EngineVision.__new__(vision_glimmer.EngineVision)
src = open(vision_glimmer.__file__).read()
check("videos have a room of their own", "self.reel.take(" in src and src.count("self.room.take(") == 1)

# a video's time does not run while it waits for its room; a picture does not wait for it
v.reel, v.room, v.words = vision_glimmer.Room(100), vision_glimmer.Room(vision_glimmer.MAX_PIXELS), lambda keys: None
v.engine = type("E", (), {"h": None, "lib": type("L", (), {"qe_video_submit": staticmethod(lambda *a: 1)})})
clip = vision_glimmer.Shown([], [b"k"], 1, (1920, 1080), [0, 40])   # (between two frames that are taken the clock is looked at)
video.MAX_S = 1.0
held, go = threading.Event(), threading.Event()


def other():
    with v.reel.take(100):
        held.set()
        go.wait()


threading.Thread(target=other, daemon=True).start()
held.wait()
threading.Timer(1.5, go.set).start()
r, s = why(lambda: list(v.roll(clip, [0], data)))
check("a video that waits 1.5 s for its room, with 1 s to decode: decoded", r == [1] and s > 1.2, (r, s))
video.MAX_S = 180.0

# ---- what is remembered: by the positions it takes
v.known, v.size_of_known, v.mu, v.too_long, v.engine, v.job = vision_glimmer.collections.OrderedDict(), 0, threading.Lock(), lambda ids: None, None, lambda shown, file, skip=False, web=(): (None, 0)
v.pad, v.vid, v.video, v.skips = 5, 6, False, False
v.picture = lambda dg, data: vision_glimmer.Shown([1 << 30] * 1000, [dg], 1000, (28, 28))
was, vision_glimmer.KEPT_RUNS = vision_glimmer.KEPT_RUNS, 10_000
one = vision_glimmer.array.array("i", [5])
for i in range(50):
    for _ in range(2):   # (the second time it is known)
        v._expand(one, [(b"%d" % i, None, None, None)], lambda i: b"")
check("50 pictures of 1,000 positions, room for 10,000: the last 10", len(v.known) == 10 and v.size_of_known == 10_000 and list(v.known)[-1] == b"49", (len(v.known), v.size_of_known))
vision_glimmer.KEPT_RUNS = was

# ---- a url: its size, its time
stop = threading.Event()


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # (chunks are none otherwise)
    close_connection = True

    def do_GET(self):
        self.send_response(200)
        if self.path == "/pieces":
            self.send_header("transfer-encoding", "chunked")
        if self.path == "/said":
            self.send_header("content-length", str(1 << 40))
        if self.path == "/broken":
            self.send_header("content-length", "1000000")
        self.end_headers()
        try:
            if self.path == "/ok":
                self.wfile.write(b"x" * 3_000_000)
            if self.path == "/broken":
                self.wfile.write(b"x" * 400_000)
            if self.path == "/pieces":   # chunked, broken off inside the second chunk
                self.wfile.write(b"5\r\nhello\r\nff\r\nand no more")
            while self.path in ("/endless", "/drips", "/said") and not stop.is_set():
                self.wfile.write(b"x" * (1 << 20) if self.path == "/endless" else b"x")
                self.wfile.flush()
                if self.path != "/endless":
                    time.sleep(.05)
        except OSError:
            pass

    def log_message(self, *a):
        pass


web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
web.daemon_threads = True
threading.Thread(target=web.serve_forever, daemon=True).start()
u = f"http://127.0.0.1:{web.server_port}"
check("a url is read whole", why(lambda: len(vision_input.load_image_bytes(u + "/ok")))[0] == 3_000_000)
for path in ("/broken", "/pieces"):
    r, s = why(lambda: vision_input.load_image_bytes(u + path))
    check(f"a url that breaks off ({path[1:]}): an error, not half a file", isinstance(r, Exception), r if isinstance(r, Exception) else len(r))
vision_input.URL_BYTES = 20 << 20
r, s = why(lambda: vision_input.load_image_bytes(u + "/endless"))
check("a url without an end: refused at the limit", isinstance(r, ValueError) and "more than 20 MB" in str(r), r)
r, s = why(lambda: vision_input.load_image_bytes(u + "/said"))
check("a url that says it is too long: at once", isinstance(r, ValueError) and "more than 20 MB" in str(r) and s < 1, (r, s))
vision_input.URL_S = .5
r, s = why(lambda: vision_input.load_image_bytes(u + "/drips"))
check("a url that drips: refused in time", isinstance(r, ValueError) and "took more than" in str(r) and s < 2, (r, s))
stop.set()
web.shutdown()


# ---- a note about the side of a picture that only Pillow finds
def chunk(t, x):
    return struct.pack(">I", len(x)) + t + x + struct.pack(">I", zlib.crc32(t + x))


im = Image.fromarray((np.arange(40 * 60 * 3) % 251).astype(np.uint8).reshape(40, 60, 3))   # 60 wide
ex = Image.Exif()
ex[0x0112] = 6
exif = ex.tobytes()
exif = exif[6:] if exif[:6] == b"Exif\0\0" else exif
b = io.BytesIO()
im.save(b, "PNG")
png = b.getvalue()
end, at = png.rindex(b"IEND") - 4, png.index(b"IDAT") - 4
xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
files = {"PNG, note behind the pixels": (png[:end] + chunk(b"eXIf", exif) + png[end:], (60, 40)), "PNG, note in its XMP": (png[:at] + chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + xmp) + png[at:], (60, 40))}
for kind in ("JPEG", "PNG", "TIFF", "WEBP"):
    b = io.BytesIO()
    im.save(b, kind, exif=ex)
    files[f"{kind}, note in front"] = b.getvalue(), (40, 60)
for name, (data, want) in files.items():
    img, size = image_files.open_image(data)
    got = image_files.on_white(image_files.as_seen(img)).size
    check(f"{name}: the size of the header is the size that is decoded", size == got == want, (size, got, want))

# ---- the replica front counts a video like a picture
from core.replica import DATA_STR  # noqa: E402
check("a video as a data url is no long prompt", all(DATA_STR.search(f'"data:{t};base64,{"A" * 1000}"') for t in ("image/png", "video/mp4")))
print(f"{tally[0]} of {tally[1]}")
sys.exit(tally[0] != tally[1])
