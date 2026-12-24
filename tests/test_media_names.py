"""CPU test: a video of a request can name another file; the server must not follow it.   python3 tests/test_media_names.py

Play lists (DASH, HLS, ffconcat, SDP) that name a second video, alone and behind the marks of real containers, by OpenCV and by ffmpeg; for ffmpeg the same lists when the check of
the first bytes is left out: then the list of allowed readers has to stop them (OpenCV cannot be told which readers it may use).
Real files are read as before."""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from features import video  # noqa: E402

tally = [0, 0]


def check(name, ok, got=""):
    tally[0] += bool(ok)
    tally[1] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else ': ' + str(got)[:300]}", flush=True)


d = tempfile.mkdtemp()
other = os.path.join(d, "other.mp4")   # the file that a request must not reach: red
if shutil.which("ffmpeg"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=10:d=2", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", other], check=True)
else:
    import cv2
    import numpy as np
    w = cv2.VideoWriter(other, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(20):
        w.write(np.full((240, 320, 3), (0, 0, 255), np.uint8))
    w.release()
real = open(other, "rb").read()


def dash(front):
    return (front + '<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" profiles="urn:mpeg:dash:profile:isoff-on-demand:2011" type="static" mediaPresentationDuration="PT2S" minBufferTime="PT1S">'
            '<Period><AdaptationSet mimeType="video/mp4" contentType="video"><Representation id="0" bandwidth="1000" width="320" height="240" codecs="avc1.42c01e">'
            f'<BaseURL>file://{other}</BaseURL></Representation></AdaptationSet></Period></MPD>').encode()


LISTS = {"DASH behind <!--free-->": dash("<!--free-->"), "DASH behind <!--wide-->": dash("<!--wide-->"), "DASH": dash(""),
         "HLS": f"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n{other}\n#EXT-X-ENDLIST\n".encode(), "HLS, name beside it": b"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\nother.mp4\n#EXT-X-ENDLIST\n",
         "ffconcat": b"ffconcat version 1.0\nfile other.mp4\n", "SDP": b"v=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\nm=video 5004 RTP/AVP 96\na=rtpmap:96 H264/90000\n"}


def look(open_it):
    """what a decoder makes of it: its first pixel, or why not"""
    try:
        with open_it() as c:
            return tuple(next(iter(c.frames([0])))[:3])
    except ValueError as e:
        return e


class Direct:
    """the decoder without the look at the first bytes"""
    def __init__(self, data):
        self.path = os.path.join(d, "qe_video_test")   # (beside other.mp4: a name without a folder would find it)
        with open(self.path, "wb") as f:
            f.write(data)

    def __enter__(self):
        self.clip = video.Clip(self.path)
        return self.clip

    def __exit__(self, *_):
        self.clip.close()


try:
    import cv2 as real_cv
except ImportError:
    real_cv = None
for way in ("OpenCV", "ffmpeg"):
    if way == "OpenCV" and real_cv is None or way == "ffmpeg" and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        print(f"skip: no {way}")
        continue
    if way == "ffmpeg":
        sys.modules["cv2"] = None   # (import cv2 fails)
    px = look(lambda: video.open_video(real))
    check(f"{way}: the real file is read", isinstance(px, tuple) and px[0] > 200 and px[1] < 60, px)
    for name, data in LISTS.items():
        got = look(lambda: video.open_video(data))
        check(f"{way}, {name}: refused before a decoder sees it", isinstance(got, ValueError) and "not a video" in str(got), got)
        if way == "OpenCV":
            continue
        got = look(lambda: Direct(data))
        check(f"{way}, {name}: not followed by the decoder either", isinstance(got, ValueError), f"first pixel {got}: the other file's picture")
    # whatever a container's mark lets pass: the lists behind it are not read. (A box of a length that can be true, too: `n` bytes, or to the end)
    fronts = [k for k in video.KINDS] + [struct.pack(">I", n) + b for b in video.BOXES for n in (0, 1, 8, 200)] + [b"OggS\n", b"FLV\n", b"RIFF\0\0\0\0AVI ", b"RIFF    AVI\n", b"\n\n\n\nfree", b"\0\0\0\x08free\0\0\0\0mdat"]
    reached = [(f, name) for f in fronts for name, data in LISTS.items() if isinstance(look(lambda: video.open_video(f + data + b" " * 400)), tuple)]
    check(f"{way}: {len(fronts)} marks of containers in front of {len(LISTS)} lists: the other file is never reached", not reached, reached)
if real_cv is not None:
    sys.modules["cv2"] = real_cv
else:
    sys.modules.pop("cv2", None)

# ---- the first box of an MP4 or MOV file has a length that can be true
box = lambda n, name: struct.pack(">I", n) + name + b"\0" * 40   # noqa: E731
check("a first box: 0 (to the end), 1 (a long length), 8 to the file's length", all(video.is_video(box(n, b"ftyp")) for n in (0, 1, 8, 48)))
check("a first box longer than the file, or shorter than its head", not any(video.is_video(box(n, b"free")) for n in (2, 7, 49, 0x3C212D2D)))

# a text whose first four bytes, read as a length, fit into a large file: blanks in front of the "<" (a play list padded with blanks)
text = b'\t<?afree ?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011">'
check("a play list behind a blank, as long as its first bytes say", not any(video.is_video(t.ljust(int.from_bytes(t[:4], "big"))) for t in (text, b"\n\n\n<free:MPD>")))

shutil.rmtree(d)
print(f"{tally[0]} of {tally[1]}")
sys.exit(tally[0] != tally[1])
