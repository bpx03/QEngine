"""Frames of a video for a model that takes them in pairs (Muse Glimmer 1.5): which ones, at what time, and their pixels, one pair after the other.

The rules are those of the model's video processor (processor_config.json): 2 frames a second, at most 600, an even number, spread over the whole
video from its first to its last frame; the time in front of a pair is that of its first frame. A longer video is seen more thinly, never cut.
Decoding: OpenCV (requirements.txt has it for the images of Mistral 5); ffmpeg and ffprobe on the PATH where it is missing, or has no decoder for a file (AV1).
No torch here."""
import contextlib
import contextvars
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

import qe_env

FPS, MOST = 2.0, 600
RATE = 24.0  # of a file that does not say it, as the vendor
MAX_PIXELS = 8192 * 4320  # of a frame
MAX_FRAMES = 432_000  # of a file: 2 hours at 60 a second; all of them are decoded, whatever is taken
MAX_S = 180.0  # for all of it: about 2 hours of 1920 x 1080 at 30 a second on 6 cores
# ffmpeg chooses a reader by marks that may stand anywhere in the first bytes, and some readers (dash, hls, concat, imf) open the files that stand inside the file. Two barriers:
# - the first bytes are those of a real container and never those of a text, which these readers need from the first byte on. For OpenCV the only one: it cannot be told more
#   (4.11 ignores OPENCV_FFMPEG_CAPTURE_OPTIONS)
# - ffmpeg and ffprobe may use the readers of these containers only, and open nothing but the file itself
KINDS = (b"\x1aE\xdf\xa3", b"OggS\x00", b"FLV\x01", b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3")
BOXES = (b"ftyp", b"moov", b"mdat", b"wide", b"free")  # the first one of an MP4 or MOV file
# The request's client, for the thread that decodes: a threading.Event that is set when it has left (Generator.prompt_async sets both). Decoding ends
# between two frames then: nobody waits for the rest
LEFT = contextvars.ContextVar("qe_video_client_left", default=None)

class Left(threading.Event):
    """LEFT of a request that is in the scheduler already: `cancelled` says that its client is gone"""

    def __init__(self, cancelled):
        super().__init__()
        self.cancelled = cancelled

    def is_set(self):
        return super().is_set() or self.cancelled()


COUNTS = contextvars.ContextVar("qe_video_only_counted", default=False)  # the request only counts tokens: no picture of a file is decoded for the engine. (A video that
# does not say how many frames it has is gone through once, Clip; what came out is kept for the request behind it, EngineVision._expand)


class ClientLeft(ValueError):
    """The client of this request has left: its video is not decoded further"""


NO_DECODER = "this server cannot decode videos: it needs opencv-python-headless (pip) or ffmpeg"


def ffmpeg():
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def opencv():
    """The module, None: not here, or here and it does not load (opencv-python in a system without libGL)"""
    try:
        import cv2
        return cv2
    except Exception:   # (ImportError as a rule)
        return None


def decoder():
    """What decodes videos here: OpenCV, ffmpeg or nothing (""). Asked once, at the server's start: only there may the environment be written (qe_env.ENV_LOCK)"""
    with qe_env.env_write():
        os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")   # (else a line in the log for every packet of a file that OpenCV cannot decode)
    return "OpenCV" if opencv() else "ffmpeg" if ffmpeg() else ""


FF_ONLY = ["-format_whitelist", "mov,matroska,avi,flv,mpegts,mpeg,mpegvideo,ogg", "-protocol_whitelist", "file"]


def is_video(data):
    """By its first bytes: a real container"""
    box = int.from_bytes(data[:4], "big")  # its length; 0: to the end of the file; 1: the length stands behind the name
    if data[4:8] in BOXES:
        return data[:4].lstrip(b" \t\r\n")[:1] != b"<" and (box < 2 or 8 <= box <= len(data))
    return data.startswith(KINDS) or data[:4] == b"RIFF" and data[8:11] == b"AVI" or len(data) > 376 and data[0] == data[188] == data[376] == 0x47


def choose(total, rate, fps=None, most=None):
    """The frames that are taken of `total` at `rate` a second, rising. As torch.linspace(0, total - 1, n).long()"""
    fps, most = fps or FPS, max(2, min(MOST, most or MOST))
    n = min(int(total * fps / rate), most, total)
    n = min(max(2, n // 2 * 2), total)
    if n < 2:
        return [0]
    f = np.float32
    step = f(total - 1) / f(n - 1)
    return [int(step * f(i)) if i < n // 2 else int(f(total - 1) - step * f(n - 1 - i)) for i in range(n)]


def times(frames, rate):
    """The text in front of each pair"""
    return [f"Time: {i / rate:.1f}s" for i in frames[::2]]


def any_of(which):
    """ffmpeg's expression for "one of these frames", as a tree: it takes no more than 100 terms in a row"""
    n = len(which) // 2
    return f"({any_of(which[:n])}+{any_of(which[n:])})" if n else f"eq(n\\,{which[0]})"


def as_they_are():
    """ffmpeg's option that hands over the chosen frames, none twice and none dropped: it has another name before 5.1"""
    v = re.match(r"ffmpeg version n?(\d+)\.(\d+)", subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout)
    return ["-vsync" if v and (int(v[1]), int(v[2])) < (5, 1) else "-fps_mode", "passthrough"]


class Clip:
    """A video file that is open: w, h, total, rate; pairs()"""

    def __init__(self, path):
        self.path, self.cap, self.until, self.left = path, None, time.monotonic() + MAX_S, LEFT.get()
        self.cv2 = opencv()
        if self.cv2 is None and not ffmpeg():
            raise ValueError(NO_DECODER)
        if self.cv2 is not None:
            try:
                self._open()
            except ValueError:
                if not ffmpeg():
                    raise
                self.cv2 = None
        if self.cv2 is not None:
            c = self.cv2
            self.w, self.h = int(self.cap.get(c.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(c.CAP_PROP_FRAME_HEIGHT))
            self.rate, self.total = self.cap.get(c.CAP_PROP_FPS), int(self.cap.get(c.CAP_PROP_FRAME_COUNT))
            if not 0 < self.total <= MAX_FRAMES:  # (a stream without an index: counted)
                self.total = 0
                while self.total <= MAX_FRAMES and self.cap.grab():
                    self.total += 1
                    self.in_time()
                self._open()
            if min(self.w, self.h, self.total) < 1 and ffmpeg():   # (it opened the file and has no decoder to count its frames with)
                self.close()
                self.cv2 = None
        if self.cv2 is None:
            o = json.loads(self.run(["ffprobe", "-v", "error", *FF_ONLY, "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=width,height,avg_frame_rate,nb_read_packets:stream_side_data=rotation",
                                           "-of", "json", path]) or "{}").get("streams") or [{}]
            o = o[0]
            a, b = (o.get("avg_frame_rate") or "0/1").split("/")
            self.w, self.h, self.total = int(o.get("width") or 0), int(o.get("height") or 0), int(o.get("nb_read_packets") or 0)
            self.rate = float(a) / float(b) if float(b) else 0.0
            if any(int(s.get("rotation") or 0) % 180 for s in o.get("side_data_list") or []):
                self.w, self.h = self.h, self.w
        if not 0 < self.rate < 1000:
            self.rate = RATE
        if self.w < 1 or self.h < 1 or self.total < 1:
            raise ValueError("no picture in this video that can be read")
        if self.w * self.h > MAX_PIXELS or self.total > MAX_FRAMES:
            raise ValueError(f"a video of {self.w} x {self.h} pixels and {self.total} frames: at most {MAX_PIXELS / 1e6:.0f} million pixels and {MAX_FRAMES} frames are read")

    def in_time(self):
        if self.left is not None and self.left.is_set():
            raise getattr(self.left, "why", None) or ClientLeft("the client has left")   # (why: the server ends, Generator.stop_requests)
        if time.monotonic() > self.until:
            raise ValueError(f"decoding this video takes more than {MAX_S:.0f} s: a shorter one, or smaller frames")

    def run(self, cmd):
        """the output of a program that has the time that is left"""
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=max(1.0, self.until - time.monotonic())).stdout
        except subprocess.TimeoutExpired:
            self.until = 0.0
            self.in_time()

    def _open(self):
        self.close()
        self.cap = self.cv2.VideoCapture(self.path, self.cv2.CAP_FFMPEG)  # (turned upright as its rotation says)
        if not self.cap.isOpened():
            raise ValueError("no video that can be read")

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def frames(self, which, chosen=()):
        """The RGB bytes of the frames `which` (rising), one after the other. A file that ends early gives the last one again that can be read of all that were
        `chosen` of it: the same one, whether they are asked for together or, later, only some of them (the others are still in the engine)"""
        last, at = None, -1
        for px in self._read(which):
            last, at = px, which[0]
            yield px
            which = which[1:]
        between = [i for i in chosen if at < i < which[0]] if which else []
        if between:
            if self.cv2 is not None:
                self._open()   # (from the beginning)
            for px in self._read(between):
                last = px
        if which and last is None:
            raise ValueError("no frame of this video can be decoded")
        for _ in which:
            yield last

    def _read(self, which):
        """As many of them as can be read, by the first decoder that reads any"""
        for way in ([self._cv] if self.cv2 is not None else []) + [self._ffmpeg] * ffmpeg():   # (ffmpeg behind OpenCV: a file it opens and has no decoder for)
            some = False
            for px in way(which):
                if px is None:
                    break
                some = True
                yield px
            if some:
                return

    def _cv(self, which):
        c, at = self.cv2, 0
        for i in which:
            self.in_time()
            while at < i and self.cap.grab():
                at += 1
                self.in_time()
            ok = at == i and self.cap.grab()
            ok, f = self.cap.retrieve() if ok else (False, None)
            at += 1
            if not ok or f is None:
                yield None
                return
            if f.shape[:2] != (self.h, self.w):
                f = c.resize(f, (self.w, self.h), interpolation=c.INTER_AREA)
            yield c.cvtColor(f, c.COLOR_BGR2RGB).tobytes()

    def _ffmpeg(self, which):
        with tempfile.TemporaryDirectory() as d:
            script = os.path.join(d, "f")
            with open(script, "w") as f:
                f.write(f"select='{any_of(which)}',scale={self.w}:{self.h}")
            p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", *FF_ONLY, "-i", self.path, "-map", "0:v:0", "-filter_script:v", script, *as_they_are(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

            def late():   # (a read waits as long as the program takes)
                self.until = 0.0
                p.kill()
            clock = threading.Timer(max(0.0, self.until - time.monotonic()), late)
            clock.daemon = True
            clock.start()
            try:
                n = self.w * self.h * 3
                for _ in which:
                    self.in_time()
                    px = p.stdout.read(n)
                    if len(px) != n:
                        self.in_time()   # ended by the clock: no early end of the file
                        yield None
                        return
                    yield px
            finally:
                clock.cancel()
                p.kill()
                p.stdout.close()
                p.wait()


@contextlib.contextmanager
def open_video(data):
    """A Clip of the file's bytes"""
    if not is_video(data):
        raise ValueError(f"not a video that can be read ({len(data)} bytes)")
    fd, path = tempfile.mkstemp(prefix="qe_video_")
    clip = None
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        clip = Clip(path)
        yield clip
    finally:
        if clip is not None:
            clip.close()
        with contextlib.suppress(OSError):
            os.remove(path)
