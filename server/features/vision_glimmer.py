"""[gl15-srv-img] Muse Glimmer 1.5 image and video input. The vision tower runs inside the engine (src/models/glimmer/vision.h), so nothing is
computed here: a file is decoded to RGB and handed over with a key made of its content, and its placeholder in the prompt becomes the image's
positions. Sizes come from the files' headers: a prompt that is too long never reaches the tower, and only what the engine does not have in its
cache is decoded, one image at a time.

A video [gl15-video] is a row of pairs of frames (features/video.py), each an image of its own to the engine:
<|vid_start|> Time: 0.0s <positions> <|vid_frame_separator|> Time: 1.0s <positions> ... <|vid_end|>.

[gl15-video-cards] Three things around a video, each with its part in core/generator.py:
- The tower computes while later frames are decoded: every hand-over wakes the scheduler (wake = Generator.tower_wake), which calls qe_vision_work between its
  steps until that says 0. A prompt that waits for its images brings the tower its time by itself (qe_prefill_more), as before.
- A client that leaves ends the decoding between two frames: prompt_async(req=...) watches the request and sets video.LEFT, a context variable that the
  prompt's thread has with the request's context.
- The tower's weights are read behind the start (serve): qe_vision_read(e, quiet) ten times a second until it says 1; Generator.quiet: nothing is open
  and nobody has asked for anything for QUIET_S. The engine reads a block of 30 MiB after a call with 1, and all of the rest when an image comes."""
import array
import collections
import contextlib
import ctypes
import hashlib
import struct
import threading
import time
import weakref

from features import video
from features.image_files import as_seen, on_white, open_image
from features.image_names import Names, places, prompt_ids
from features.vision_input import VisionUnavailable, content_ids, load_image_bytes
from qe_env import env_str

MAX_TOKENS = 4096   # of one image (the vendor's processor_config.json)
CELL = 28 * 28      # pixels of one position
GONE, NO_ROOM = -1, -3   # qe_vision_submit
KEPT = 4096         # images and videos whose place in a prompt is remembered,
KEPT_RUNS = 8_000_000   # and their positions together: about 40 MB
MAX_PIXELS = 128_000_000   # of a file, about 10 bytes each while it is decoded; all requests together decode no more than this at once
RETRY_S = 60        # the engine reads a tower that failed again after this time (vision.cu)
PAIRS = 6           # of a video, handed over at once: the engine resizes them on its threads and keeps the small ones; the same number for each of 1, 2 or 3 cards
READ_EVERY = 0.1    # seconds between two looks whether the tower's weights may be read on (serve)


class Changed(Exception):
    """A url that was read again shows something else now"""


class Rows:
    """The images of one request in the engine: held while anything holds this object (the prompt's ids do). job None: none, the prompt is
    too long"""

    def __init__(self, engine, job, n, again=None):
        """again: makes a job with all images, if some are absent from this one"""
        self.engine, self.shape, self.again = engine, (n, None), again
        self.take(job)

    def take(self, job):
        self.job = job
        if job is not None:
            weakref.finalize(self, self.engine.lib.qe_vision_release, self.engine.h, job).atexit = False   # (the engine is gone by then)

    def bring(self):
        """The absent images are needed (engine.ImagesDue). The job so far is released with this object. (Never `Changed`: none of them comes from a url)"""
        self.take(self.again())


class Room:
    """Decoding at once: images of `most` pixels together, or one, in the order of arrival"""

    def __init__(self, most):
        self.most, self.now, self.turn, self.cv = most, 0, threading.Lock(), threading.Condition()

    @contextlib.contextmanager
    def take(self, n):
        with self.turn, self.cv:
            self.cv.wait_for(lambda: not self.now or self.now + n <= self.most)
            self.now += n
        try:
            yield
        finally:
            with self.cv:
                self.now -= n
                self.cv.notify_all()


class Shown:
    """An image or a video as it stands in a prompt. run: its ids; keys: of its images in the engine; size: (w, h) of the pixels that are
    handed over; frames: of a video, two for each key; had: a request had it in the engine"""
    __slots__ = ("run", "keys", "rows", "size", "frames", "had")

    def __init__(self, run, keys, rows, size, frames=None):
        self.run, self.keys, self.rows, self.size, self.frames, self.had = array.array("i", run), keys, rows, size, frames, False


class EngineVision:
    """What core/generator.py and core/app.py ask of a vision encoder. Any thread: requests decode side by side"""
    ondemand = parallel = True
    video = False   # the engine takes pairs of frames, and there is something to decode them with
    no_video = ""   # why not, if only the decoder is missing
    too_long = staticmethod(lambda ids: None)   # Generator.too_long
    wake = staticmethod(lambda: None)   # Generator.tower_wake: pairs were handed over, the tower may begin before the prompt comes
    told = ""

    def __init__(self, engine, tok, max_tokens):
        self.engine, self.tok, self.max_tokens = engine, tok, max_tokens
        self.pad, self.begin, self.end = (tok.token_to_id(t) for t in ("<|patch|>", "<|image_start|>", "<|image_end|>"))
        self.vid, *self.marks = (tok.token_to_id(t) for t in ("<|video|>", "<|vid_start|>", "<|vid_frame_separator|>", "<|vid_end|>"))
        self.video = bool(engine.caps.get("video")) and None not in (self.vid, *self.marks)
        if self.video and not video.decoder():
            self.video, self.no_video = False, video.NO_DECODER
        self.mu, self.room, self.reel = threading.Lock(), Room(MAX_PIXELS), Room(MAX_PIXELS)   # reel: videos, which take long: no picture waits for them
        self.names = Names(lambda s: load_image_bytes(s))
        self.skips = "qe_vision_job" in engine.fns and env_str("QE_GL_IMAGE_SKIP", "1") != "0"   # QE_GL_IMAGE_SKIP=0: every image the engine no longer has is decoded, as before
        self.known, self.size_of_known = collections.OrderedDict(), 0   # digest, or (digest, frames a second, most of them) -> Shown; their positions
        self.count = {"images": 0, "cached": 0, "unavailable": 0}
        self.failed_at, self.why = None, ""      # the tower's last failure, None: it took a new image since

    @classmethod
    def open(cls, engine, tok, max_pixels):
        """(the encoder or None, the start log's line)"""
        n = max(1, min(MAX_TOKENS, int(max_pixels) // CELL))
        if not engine.caps["tower"]:
            return None, "vision: off, this engine library has no image input"
        if engine.lib.qe_vision_init(engine.h, n) != 1:
            return None, "vision: off, the checkpoint has no vision tower"
        v = cls(engine, tok, n)
        return v, f"vision: in the engine, at most {n} tokens per image (--max-image-pixels)" + (f"; video: {video.FPS:g} frames a second, at most {video.MOST}" if v.video else f"; video: off, {v.no_video}" if v.no_video else "")

    def serve(self, quiet):
        """The server is up. The tower's weights (1.74 GB, 0.9 to 1.2 s of the first image's wait) are read behind the start, a piece at a time and only while
        nobody asks for anything (quiet: Generator.quiet); an image that comes earlier reads the rest at once, inside the engine"""
        if "qe_vision_read" not in self.engine.fns:
            return

        def run():
            try:
                while self.engine.lib.qe_vision_read(self.engine.h, 1 if quiet() else 0) != 1:
                    time.sleep(READ_EVERY)
            except Exception as ex:   # (the first image reads them)
                print(f"vision: the tower's weights are not read ahead ({ex!r})", flush=True)
        threading.Thread(target=run, daemon=True, name="vision-weights").start()

    # ---- health: a tower that failed shows as broken until it takes a new image, or may be tried again (a replica front sends it none before)
    @property
    def broken_at(self):
        t = self.failed_at
        return t if t is not None and time.time() - t < RETRY_S else None

    def broken_msg(self):
        return f"{self.why}; the engine tries again after {RETRY_S} s"

    def failed(self, why):
        with self.mu:
            self.count["unavailable"] += 1
            self.failed_at, self.why = time.time(), why

    def retry_due(self):
        return False   # (no probe of its own: the next request with an image is the try)

    def _health(self):
        return dict(self.count, broken=self.broken_at is not None)

    # ---- what the engine is asked for
    @staticmethod
    def words(keys):
        return (ctypes.c_uint64 * (2 * len(keys)))(*[int.from_bytes(d[8 * i:8 * i + 8], "little") for d in keys for i in (0, 1)])

    def known_job(self, keys):
        """[gl15-img-again] A job, those that the engine does not have are absent"""
        return self.engine.lib.qe_vision_job(self.engine.h, len(keys), self.words(keys))

    def submit(self, keys, pic=None):
        """A job, or a code < 0. pic: (rgb, w, h) of the only key; without it the engine's cache alone"""
        rgb, w, h = [(t * 1)(x) for t, x in zip((ctypes.c_char_p, ctypes.c_int, ctypes.c_int), pic)] if pic else (None, None, None)
        return self.engine.lib.qe_vision_submit(self.engine.h, len(keys), rgb, w, h, self.words(keys))

    def taken(self, j):
        """The job, or the error of its code"""
        if j == NO_ROOM:   # (HTTP 503, not the client's fault)
            why = "no host memory for the image, or the vision tower could not be read"
            self.failed(why)
            raise VisionUnavailable(why + "; try again later")
        if j < 0:
            raise ValueError("the engine cannot use this image")
        return j

    # ---- an image
    def size(self, data):
        """(w, h) by the file's header, as it is to be seen"""
        s = open_image(data)[1]
        if s[0] * s[1] > MAX_PIXELS:
            raise ValueError(f"an image of {s[0]} x {s[1]} pixels: at most {MAX_PIXELS // 10**6} million are read")
        return s

    def picture(self, dg, data):
        size = self.size(data)
        n = self.engine.lib.qe_vision_tokens(self.engine.h, *size)
        if n < 1:
            raise ValueError("the engine cannot use an image of this size")
        return Shown([self.begin, *content_ids(dg, n), self.end], [dg], n, size)

    def decode(self, key, data, size):
        """Decodes one image and hands it over: its job"""
        with self.room.take(size[0] * size[1]):
            pic = on_white(as_seen(open_image(data)[0]))
            rgb = pic.tobytes()
            if pic.size != size:   # (its rows would not fit the prompt)
                raise ValueError(f"an image of {pic.size} pixels whose header says {size}")
            del pic
            return self.submit([key], (rgb, *size))

    # ---- a video
    def film(self, dg, data, fps, most):
        with video.open_video(data) as c:
            frames = video.choose(c.total, c.rate, fps, most)
            size, when = (c.w, c.h), video.times(frames, c.rate)
        n = self.engine.lib.qe_video_tokens(self.engine.h, *size)
        if n < 1:
            raise ValueError("the engine cannot use a video of this size")
        frames += frames[-1:] * (len(frames) % 2)
        # a pair is known by its video and its two frames: the same ones serve a request with other settings
        keys = [hashlib.sha256(dg + struct.pack("<4s2q", b"pair", a, b)).digest() for a, b in zip(frames[::2], frames[1::2])]
        run, (start, between, end) = array.array("i"), self.marks
        for i, (k, t) in enumerate(zip(keys, when)):
            run.append(between if i else start)
            run.extend(self.tok.encode(t, add_special_tokens=False).ids)
            run.extend(content_ids(k, n))
        run.append(end)
        return Shown(run, keys, n * len(keys), size, frames)

    def roll(self, s, gone, data):
        """Hands over the pairs `gone` of a video, a few at a time: their jobs"""
        w, h = s.size
        with self.reel.take(min(MAX_PIXELS, 2 * PAIRS * w * h)), video.open_video(data) as c:   # (in this order: a clip's time runs from its opening on)
            c.in_time()   # (the client may have left while it waited for its turn)
            which = [s.frames[2 * i + f] for i in gone for f in (0, 1)]
            once = [f for i, f in enumerate(which) if not i or f != which[i - 1]]   # (the last of an odd number stands twice)
            px, last, got = c.frames(once, s.frames), None, []
            for i, f in enumerate(which):
                if not i or f != which[i - 1]:
                    last = next(px)
                got.append(last)
                if len(got) == 2 * PAIRS or i + 1 == len(which):
                    keys = [s.keys[gone[k]] for k in range((i + 1 - len(got)) // 2, (i + 1) // 2)]
                    yield self.engine.lib.qe_video_submit(self.engine.h, len(keys), (ctypes.c_char_p * len(got))(*got), w, h, self.words(keys))
                    self.wake()   # the tower computes them while the next ones are decoded
                    got = []

    # ---- a request
    def job(self, shown, file, skip=False, web=()):
        """(one job with all images of the request, in its order; how many are absent). Each one the engine does not have is decoded alone and held until
        all are there. file(i): the bytes of source i. skip [gl15-img-again]: those that an earlier request had there and that are gone are absent, since
        their K/V is most likely there; if not, the prompt's start says so (Rows.bring). Not those of the sources `web`, urls: they may show something else by now,
        and only here the prompt can still change"""
        keys = [k for s in shown for k in s.keys]
        job, held, new, absent = self.submit(keys), [], 0, 0
        try:
            for i, s in enumerate(shown) if job == GONE else ():
                if s in shown[:i]:
                    continue
                gone = []
                for n, k in enumerate(s.keys):
                    j = self.submit([k])
                    if j == GONE:
                        gone.append(n)
                    else:
                        held.append(self.taken(j))
                if gone and skip and s.had and i not in web:
                    absent += len(gone)
                elif gone:
                    new += len(gone)
                    for j in [self.decode(s.keys[0], file(i), s.size)] if s.frames is None else self.roll(s, gone, file(i)):
                        held.append(self.taken(j))
            if new:
                self.failed_at = None
            if job == GONE:
                job = self.known_job(keys) if absent else self.submit(keys)
            if job < 0:   # (held, and yet not there: the tower failed meanwhile)
                self.failed("the vision tower failed")
                raise VisionUnavailable("the vision tower failed; try again later")
        finally:
            for j in held:
                self.engine.lib.qe_vision_release(self.engine.h, j)
            with self.mu:
                self.count["images"] += len(keys)
                self.count["cached"] += len(keys) - new if job >= 0 else 0
        self.told = f"{new} new" + (f", {absent} not decoded: an earlier request had them" if absent else "")
        return job, absent

    def expand(self, ids, images):
        """expand_sources for files in memory; the ids as a list"""
        out, *rest = self._expand(array.array("i", ids), [(hashlib.sha256(x).digest(), None, None, None) for x in images], lambda i: images[i])
        return (out.tolist(), *rest)

    def expand_sources(self, ids, sources, again=()):
        """Every <|patch|> of the template becomes <|image_start|>, the image's positions, <|image_end|>; every <|video|> its pairs with their
        times. The ids of the positions come from the content: the same image continues a cached prompt, another one does not. sources: urls or
        base64, of a video (source, frames a second, most of them); known ones are not read again, but for the urls `again` (Names.of).
        (ids as an array('i'), Rows, no positions of their own, 0)"""
        with self.names.request() as read:
            what, files, web = [], {}, set()
            for i, s in enumerate(sources):
                film = isinstance(s, tuple)
                try:
                    dg, data = read.of(s[0] if film else s, i in again)
                except Exception as ex:
                    raise ValueError(f"{'video' if film else 'image'} {i + 1} of {len(sources)}: {ex}") from ex
                if (s[0] if film else s).startswith(("http://", "https://")):
                    web.add(i)
                what.append((dg, s if film else None, *(s[1:] if film else (None, None))))
                if data is not None:
                    files[i] = data

            def file(i):   # known, but its rows have left the engine: it is read again, and what comes then has its own digest
                if i not in files:
                    src = sources[i][0] if isinstance(sources[i], tuple) else sources[i]
                    files[i] = load_image_bytes(src)
                    dg = hashlib.sha256(files[i]).digest()
                    if dg != what[i][0]:
                        self.names.renew(src, dg)
                        what[i] = (dg, *what[i][1:])
                        raise Changed()
                return files[i]
            while True:   # (every source is read again once at most)
                try:
                    r = self._expand(ids, what, file, web)
                    break
                except Changed:
                    pass
            files.clear()   # (Rows.bring reads them again, if it comes to that)
            if self.too_long(r[0]):   # (the route refuses it)
                read.drop()
            elif video.COUNTS.get():   # (of a picture only the header was looked at, and the request itself reads the file again)
                read.drop(but=[s[0] for s in sources if isinstance(s, tuple)])
            return r

    def _expand(self, ids, what, file, web=()):
        at = sorted(places(ids, self.pad) + (places(ids, self.vid) if self.video else []))
        if [ids[p] == self.vid for p in at] != [film is not None for _, film, *_ in what]:
            raise ValueError(f"{len(what)} images but {len(at)} image placeholders")
        shown, fresh = [], {}
        for i, (dg, film, fps, most) in enumerate(what):
            key = dg if film is None else (dg, fps, most)
            with self.mu:
                s = self.known.get(key) or fresh.get(key)
            if s is None:
                try:
                    s = fresh[key] = self.picture(dg, file(i)) if film is None else self.film(dg, file(i), fps, most)
                except (Changed, VisionUnavailable):   # (the latter: HTTP 503, also as one of several files)
                    raise
                except Exception as ex:
                    if len(what) == 1:
                        raise
                    raise ValueError(f"{'image' if film is None else 'video'} {i + 1} of {len(what)}: {ex}") from ex
            shown.append(s)
        out, rows = prompt_ids(ids, at, [s.run for s in shown]), sum(s.rows for s in shown)
        if self.too_long(out):   # (the route refuses it)
            return out, Rows(self.engine, None, rows), None, 0
        if video.COUNTS.get():
            self.keep([(x, s) for x, s in zip(what, shown) if x[1] is not None])   # (looking at a video can take minutes, a picture's header nothing)
            return out, Rows(self.engine, None, rows), None, 0
        job, absent = self.job(shown, file, self.skips, web)
        for s in shown:
            s.had = True
        rows = Rows(self.engine, job, rows, (lambda: self.job(shown, file)[0]) if absent else None)
        self.keep(zip(what, shown))   # (only of files that could be read)
        return out, rows, None, 0

    def keep(self, seen):
        """What was found out about these files, for the next request with them"""
        with self.mu:
            for (dg, film, fps, most), s in seen:
                key = dg if film is None else (dg, fps, most)
                old = self.known.pop(key, None)
                self.size_of_known += len(s.run) - (len(old.run) if old else 0)
                self.known[key] = s
            while len(self.known) > KEPT or self.size_of_known > KEPT_RUNS and len(self.known) > 1:
                self.size_of_known -= len(self.known.popitem(last=False)[1].run)
