"""CPU test of server/features/video.py: which frames a video gives, when, and their pixels, by OpenCV and by ffmpeg.   python3 tests/test_video.py"""
import os
import shutil
import subprocess
import sys
import tempfile

from unittest import mock
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from features import video  # noqa: E402

tally = [0, 0]


def check(name, ok, got=""):
    tally[0] += bool(ok)
    tally[1] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else ': ' + str(got)[:400]}", flush=True)


# ---- the choice
check("10 s at 30: 20 frames, the first and the last", len(video.choose(300, 30)) == 20 and video.choose(300, 30)[0] == 0 and video.choose(300, 30)[-1] == 299)
check("an hour: 600 frames over all of it", len(video.choose(108000, 30)) == 600 and video.choose(108000, 30)[-1] == 107999)
check("an odd number is made even", len(video.choose(75, 30)) == 4, video.choose(75, 30))
check("a short clip: 2 frames; one frame: that one", video.choose(5, 30) == [0, 4] and video.choose(1, 30) == [0])
check("fewer frames than asked for: each once", video.choose(3, 1) == [0, 1] or video.choose(3, 1) == [0, 2], video.choose(3, 1))
check("a request may ask for more or fewer a second, never above 600", len(video.choose(300, 30, 1)) == 10 and len(video.choose(3000, 30, 30)) == 600 and len(video.choose(300, 30, 2, 8)) == 8)
check("times", video.times([0, 15, 31, 46], 30) == ["Time: 0.0s", "Time: 1.0s"], video.times([0, 15, 31, 46], 30))
try:
    import torch
    bad = 0
    for total in list(range(1, 400)) + [1799, 1800, 5400, 107892, 216000]:
        for rate in (10, 23.976, 25, 29.97, 60):
            got = video.choose(total, rate)
            n = min(int(total * 2.0 / rate), 600, total)
            n = min(max(2, n // 2 * 2), total)
            bad += got != torch.linspace(0, total - 1, n).long().tolist()
    check("the frames of the vendor's rule (torch.linspace), 2,020 cases", not bad, bad)
except ImportError:
    print("skip: no torch")

# ---- files
d = tempfile.mkdtemp()
W, H, N, RATE = 320, 240, 90, 30


def picture(i):
    """frame i: a grey that says its number, a white bar that moves"""
    a = np.zeros((H, W, 3), np.uint8)
    a[:] = (40 + i, 40 + i, 40 + i)
    a[20:60, i * 3:i * 3 + 20] = 255
    a[200:, :, 0], a[200:, :, 1:] = 230, 20  # a red strip below
    return a


def number(px, w=W, h=H):
    return int(round(float(np.frombuffer(px, np.uint8).reshape(h, w, 3)[100:180, 40:280].mean()))) - 40


files = {}
if shutil.which("ffmpeg"):
    raw = b"".join(picture(i).tobytes() for i in range(N))
    for name, args in {"h264.mp4": ["-c:v", "libopenh264"], "x264.mp4": ["-c:v", "libx264", "-crf", "12"], "mpeg4.mp4": ["-c:v", "mpeg4", "-q:v", "2"], "vp9.webm": ["-c:v", "libvpx-vp9", "-crf", "12", "-b:v", "0"], "mjpeg.avi": ["-c:v", "mjpeg", "-q:v", "2"],
                       "mpeg4.mkv": ["-c:v", "mpeg4", "-q:v", "2"]}.items():
        p = os.path.join(d, name)
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(RATE), "-i", "-", *args, "-pix_fmt", "yuvj420p" if "mjpeg" in name else "yuv420p", p], input=raw, capture_output=True)
        if r.returncode == 0 and os.path.getsize(p):
            files[name] = open(p, "rb").read()
else:
    import cv2
    p = os.path.join(d, "mpeg4.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), RATE, (W, H))
    for i in range(N):
        w.write(picture(i)[..., ::-1])
    w.release()
    files["mpeg4.mp4"] = open(p, "rb").read()
try:
    import cv2 as real_cv
except ImportError:
    real_cv = None
for way in ("OpenCV", "ffmpeg"):
    if way == "ffmpeg":
        if not shutil.which("ffmpeg"):
            continue
        sys.modules["cv2"] = None  # (import cv2 fails)
    for name, data in files.items():
        try:
            with video.open_video(data) as c:
                want = video.choose(c.total, c.rate)
                got = [number(x) for x in c.frames(want)]
                far = max(abs(a - b) for a, b in zip(got, want))
                check(f"{way}, {name}: {c.w} x {c.h}, {c.total} frames at {c.rate:.1f}: {len(want)} right frames", (c.w, c.h, c.total) == (W, H, N) and abs(c.rate - RATE) < .1 and len(got) == len(want) == 6 and far <= 4, (c.w, c.h, c.total, c.rate, want, got))
            with video.open_video(data) as c:
                px = np.frombuffer(next(iter(c.frames([0]))), np.uint8).reshape(H, W, 3)[215:230, 100:200].mean((0, 1))
            check(f"{way}, {name}: red is red", px[0] > 180 and px[1] < 70 and px[2] < 70, px)
        except Exception as e:
            check(f"{way}, {name}", False, repr(e))
if real_cv is not None:
    sys.modules["cv2"] = real_cv
else:
    sys.modules.pop("cv2", None)
some = next(iter(files.values()))
# ---- ffmpeg takes at most 100 terms in a row: a video of more than 50 s has more frames to choose
if shutil.which("ffmpeg") and shutil.which("ffprobe"):
    long = os.path.join(d, "long.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=2:duration=310", "-pix_fmt", "yuv420p", long], check=True)
    whole = subprocess.run(["ffmpeg", "-v", "error", "-i", long, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    whole = [whole[i:i + 64 * 48 * 3] for i in range(0, len(whole), 64 * 48 * 3)]
    had, sys.modules["cv2"] = sys.modules.get("cv2"), None
    for n in (100, 101, 600):
        try:
            with video.open_video(open(long, "rb").read()) as c:
                got = [x for x in c.frames(list(range(3, 3 + n)))]
            check(f"ffmpeg alone, {n} frames of one video", got == whole[3:3 + n], (len(got), len(whole)))
        except ValueError as e:
            check(f"ffmpeg alone, {n} frames of one video", False, e)
    if had is None:
        sys.modules.pop("cv2")
    else:
        sys.modules["cv2"] = had
    # which name of the option which version gets
    for name, want in (("4.4.2-0ubuntu0.22.04.1", "-vsync"), ("5.0.1", "-vsync"), ("n4.4.1", "-vsync"), ("5.1", "-fps_mode"), ("5.1.6-0+deb12u1", "-fps_mode"), ("8.1.3", "-fps_mode"), ("N-118193-g5f38c82536", "-fps_mode")):
        with mock.patch.object(video.subprocess, "run", return_value=mock.Mock(stdout=f"ffmpeg version {name} Copyright (c) 2000")):
            got = video.as_they_are()
        check(f"ffmpeg {name}: {want}", got == [want, "passthrough"], got)
    # an ffmpeg from before 5.1 (Ubuntu 22.04 has 4.4) does not know -fps_mode
    old, path = os.path.join(d, "old"), os.environ["PATH"]
    os.mkdir(old)
    for x, more in (("ffmpeg", """if [ "$1" = -version ]; then echo "ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright"; exit; fi
a=(); for x in "$@"; do [ "$x" = -fps_mode ] && { echo "Unrecognized option 'fps_mode'." >&2; exit 1; }; [ "$x" = -vsync ] && x=OWN; a+=("$x"); done; set -- "${a[@]}"
""".replace("OWN", video.as_they_are()[0])), ("ffprobe", "")):
        with open(os.path.join(old, x), "w") as f:
            f.write(f"#!/bin/bash\n{more}exec {shutil.which(x)} \"$@\"\n")
        os.chmod(os.path.join(old, x), 0o755)
    had, sys.modules["cv2"], os.environ["PATH"] = sys.modules.get("cv2"), None, old + os.pathsep + path
    try:
        with video.open_video(open(long, "rb").read()) as c:
            got = list(c.frames([0, 5, 9]))
        check("ffmpeg 4.4 is asked with its own name", video.as_they_are()[0] == "-vsync", video.as_they_are())
        check("ffmpeg 4.4, which has another name for the option", got == [whole[i] for i in (0, 5, 9)], len(got))
    except ValueError as e:
        check("ffmpeg 4.4, which has another name for the option", False, e)
    os.environ["PATH"] = path
    if had is None:
        sys.modules.pop("cv2")
    else:
        sys.modules["cv2"] = had
# ---- who decodes: nobody, or ffmpeg where OpenCV opens a file and has no decoder for it (AV1)
which, had = shutil.which, sys.modules.get("cv2")
sys.modules["cv2"], shutil.which = None, lambda n: None
try:
    check("no OpenCV and no ffmpeg: known before a request comes", video.decoder() == "", video.decoder())
finally:
    shutil.which = which
    sys.modules.pop("cv2") if had is None else sys.modules.update(cv2=had)
check("a decoder is here", video.decoder() in ("OpenCV", "ffmpeg"), video.decoder())
bad = os.path.join(d, "bad")   # OpenCV is installed and does not load
os.mkdir(bad)
with open(os.path.join(bad, "cv2.py"), "w") as f:
    f.write("raise ImportError('libGL.so.1: cannot open shared object file: No such file or directory')\n")
had = sys.modules.pop("cv2", None)
sys.path.insert(0, bad)
shutil.which = lambda n: None
try:
    check("OpenCV that does not load, no ffmpeg: no decoder, known before a request comes", video.decoder() == "", video.decoder())
finally:
    shutil.which = which
    sys.path.remove(bad)
    sys.modules.pop("cv2", None)
    if had is not None:
        sys.modules["cv2"] = had
# the environment is written at the start, where decoder() is asked, never by a request
os.environ.pop("OPENCV_FFMPEG_LOGLEVEL", None)
with video.open_video(some) as c:
    next(iter(c.frames([0])))
quiet = "OPENCV_FFMPEG_LOGLEVEL" not in os.environ
video.decoder()
check("a request does not write the environment, the start does", quiet and os.environ.get("OPENCV_FFMPEG_LOGLEVEL") == "-8", (quiet, os.environ.get("OPENCV_FFMPEG_LOGLEVEL")))
if real_cv is not None and shutil.which("ffmpeg") and shutil.which("ffprobe"):
    class Blind:
        """cv2, but no frame can be decoded"""
        def __getattr__(self, k):
            return getattr(real_cv, k)

        class VideoCapture:
            def __init__(self, *a):
                self.c = real_cv.VideoCapture(*a)

            def __getattr__(self, k):
                return getattr(self.c, k)

            def grab(self):
                return False
    sys.modules["cv2"] = Blind()
    try:
        with video.open_video(some) as c:
            want = video.choose(c.total, c.rate)
            got = [number(x) for x in c.frames(want)]
        check("OpenCV decodes no frame: ffmpeg gives the right ones", max(abs(a - b) for a, b in zip(got, want)) <= 4 and len(got) == 6, got)
    except ValueError as e:
        check("OpenCV decodes no frame: ffmpeg gives the right ones", False, e)
    # the same for a file that does not say how many frames it has: OpenCV would count them by decoding. Looked at twice, as a request does (first to count its tokens, then
    # to decode): the same number, size and rate, so the frames that were chosen at the first look are those that are decoded at the second
    Blind.VideoCapture.get = lambda self, k: 0 if k == real_cv.CAP_PROP_FRAME_COUNT else self.c.get(k)
    try:
        looks = []
        for _ in range(2):
            with video.open_video(some) as c:
                looks.append((c.w, c.h, c.total, round(c.rate, 2)))
                want = video.choose(c.total, c.rate)
                got = [number(x) for x in c.frames(want)]
        check("nor counts them: ffmpeg does, the same at every look", looks[0] == looks[1] and looks[0][:3] == (W, H, N) and max(abs(a - b) for a, b in zip(got, want)) <= 4 and len(got) == 6, (looks, got))
    except ValueError as e:
        check("nor counts them: ffmpeg does, the same at every look", False, e)
    sys.modules["cv2"] = real_cv
for name, data in (("text", b"#EXTM3U\n#EXT-X-TARGETDURATION:5\nfile:///etc/passwd\n"), ("a list of files", b"ffconcat version 1.0\nfile /etc/hostname\n"), ("nothing", b""), ("a picture", b"\x89PNG\r\n\x1a\n" + b"0" * 500)):
    try:
        with video.open_video(data):
            check(f"{name}: refused", False)
    except ValueError as e:
        check(f"{name}: refused before a decoder sees it", "not a video" in str(e), e)
try:
    with video.open_video(some[:600]) as c:
        list(c.frames([0, 1]))
    check("a file cut off after 600 bytes: refused", False)
except ValueError as e:
    check("a file cut off after 600 bytes: refused", True)
if "mpeg4.mkv" in files or "mjpeg.avi" in files:
    cut = files.get("mpeg4.mkv") or files["mjpeg.avi"]
    try:
        with video.open_video(cut[:len(cut) * 2 // 3]) as c:
            n = len(list(c.frames(video.choose(N, RATE))))
        check("a file that ends early: its last frame stands for the missing ones", n == 6, n)
        # some of its pairs are asked for later, alone (the others are still in the engine): the same pictures as in the first turn
        for way in ("OpenCV", "ffmpeg"):
            if way == "ffmpeg":
                if not shutil.which("ffmpeg"):
                    continue
                sys.modules["cv2"] = None
            try:
                with video.open_video(cut[:len(cut) * 2 // 3]) as c:
                    want = list(range(0, N, 4))
                    whole = list(c.frames(want))
                there = next(i for i in range(len(want)) if whole[i:] == whole[i:i + 1] * (len(want) - i))   # the last one that can be read
                for what, k in (("the last two", [-2, -1]), ("an early one and the last", [1, -1])):
                    with video.open_video(cut[:len(cut) * 2 // 3]) as c:
                        ask = [want[i] for i in k]
                        try:
                            some_ = list(c.frames(ask, want))
                        except TypeError:   # (a server before this)
                            some_ = list(c.frames(ask))
                    check(f"{way}: of a file that ends early {what} alone: the pictures of the first turn", there < len(want) - 2 and some_ == [whole[i] for i in k], (there, len(want), [x == whole[i] for x, i in zip(some_, k)]))
            except ValueError as e:
                check(f"{way}: of a file that ends early the last ones alone", False, e)
        if real_cv is not None:
            sys.modules["cv2"] = real_cv
        else:
            sys.modules.pop("cv2", None)
    except ValueError as e:
        check("a file that ends early", False, e)
# a client that leaves: the decoding ends between two frames. The event is set by the route's side (Generator.prompt_async), the decoding thread has the request's context
import asyncio  # noqa: E402
import threading  # noqa: E402


def leaving(data, step):
    """frames decoded when the client leaves behind the fourth of 30; how the decoding ended"""
    got = 0
    try:
        with video.open_video(data) as c:
            for _ in c.frames(list(range(0, 30 * step, step))):
                got += 1
                if got == 4:
                    video.LEFT.get().set()
        return got, "all frames were decoded"
    except getattr(video, "ClientLeft", ()) as e:
        return got, e


async def request(data, step):
    video.LEFT.set(threading.Event())
    return await asyncio.to_thread(leaving, data, step)   # (as prompt_async runs the prompt)
for way in ("OpenCV", "ffmpeg"):
    if way == "ffmpeg":
        if not shutil.which("ffmpeg"):
            continue
        sys.modules["cv2"] = None
    for step in (3, 1):
        try:
            got, how = asyncio.run(request(some, step))
            check(f"{way}: the client leaves behind the fourth of 30 frames (every {step}.): no fifth one is decoded", got == 4 and not isinstance(how, str), (got, how))
        except Exception as e:
            check(f"{way}: the client leaves", False, repr(e))
if real_cv is not None:
    sys.modules["cv2"] = real_cv
else:
    sys.modules.pop("cv2", None)
with video.open_video(some) as c:
    check("no request (a test, a tool): decoded to the end", len(list(c.frames([0, 1, 2]))) == 3)
before = [f for f in os.listdir(tempfile.gettempdir()) if f.startswith("qe_video_")]
check("no temporary file is left", not before, before)
shutil.rmtree(d)
print(f"{tally[0]} of {tally[1]}")
sys.exit(tally[0] != tally[1])
