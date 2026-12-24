"""What the server needs of image input on every model: the bytes of an image, the prompt ids of its rows, the error of an encoder that is
down. No torch and no Pillow here: Muse Glimmer 1.5 has its encoder in the engine and runs where torch is not installed."""
import base64
import hashlib
import time
import urllib.request

IMG_TOKEN = 1 << 30  # engine: ids >= this are image rows (kImgToken)
URL_BYTES, URL_S = 512 << 20, 120.0  # of a url: at most, all of it


def content_ids(dg, n):
    """The prompt ids of an image's n rows (>= IMG_TOKEN): row j = word j of shake_256(digest), 30 bits. The engines take
    image rows by position; these ids only key prefix matching (archive, cached-prefix probes). Each row's id comes from
    the whole digest, so two different images share their ids only if every row collides; one 30-bit base for all rows
    (base + j) made any two images with the same 30 bits identical prompts (the second answered from the first's K/V)."""
    b = hashlib.shake_256(dg).digest(4 * n)
    m = IMG_TOKEN - 1
    return [IMG_TOKEN | (int.from_bytes(b[4 * j:4 * j + 4], "little") & m) for j in range(n)]


class VisionUnavailable(RuntimeError):
    """[i127-vision-oom] the encoder failed on the device (a CUDA error, e.g. out of memory next to a full expert cache) and
    did not recover: a server-side failure (the server answers HTTP 503), not a bad input."""


def read_url(src):
    """What an http(s) url shows, up to URL_BYTES, within URL_S"""
    until, out = time.monotonic() + URL_S, bytearray()
    with urllib.request.urlopen(src, timeout=30) as r:
        said = r.headers.get("content-length") or ""
        while True:
            if len(out) > URL_BYTES or said.isdigit() and int(said) > URL_BYTES:
                raise ValueError(f"the url shows more than {URL_BYTES >> 20} MB")
            if time.monotonic() > until:
                raise ValueError(f"the url took more than {URL_S:.0f} s")
            piece = r.read1(1 << 20)  # (what is there now: a url that drips does not hold it)
            if not piece:
                if said.isdigit() and len(out) < int(said):  # (read1 ends quietly there)
                    raise ValueError(f"the url broke off after {len(out)} of {said} bytes")
                return bytes(out)
            out += piece


def load_image_bytes(src):
    """data: URL, base64 string or http(s) URL -> raw bytes."""
    if src.startswith("data:"):
        return base64.b64decode(src.split(",", 1)[1])
    if src.startswith("http://") or src.startswith("https://"):
        return read_url(src)
    return base64.b64decode(src)
