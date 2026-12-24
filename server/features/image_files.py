"""The pictures of requests, for every model with images: read() is the one place that opens a file. And a picture as a person sees it: upright, 8 bits a value, on white where it is
transparent (Mistral 5, Muse Glimmer 1.5). Pillow and numpy, no torch."""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


READ = ("JPEG", "MPO", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF", "HEIF")   # (MPO: the JPEG of some cameras; AVIF, HEIF: where Pillow has them)


def readers():
    """The formats that are read from a request (Image.open(formats=)): the usual ones and no other, whatever Pillow or a plugin of it learns to open"""
    Image.init()
    return [f for f in READ if f in Image.OPEN]


def read(data):
    """A file of a request as Pillow's picture, only its header is read. Any other format: PIL.UnidentifiedImageError"""
    return Image.open(io.BytesIO(data), formats=readers())


def open_image(data):
    """(the picture of a file, its (width, height) as it is to be seen): only the header is read. A photo of a phone lies on its side with a
    note how to turn it; Pillow looks for one through the whole of a PNG, so there only a note in front of the pixels counts here"""
    try:
        img = read(data)
    except UnidentifiedImageError:
        raise ValueError(f"not a picture that can be read ({len(data)} bytes; JPEG, PNG, GIF, BMP, WebP and TIFF are)") from None
    w, h = img.size
    if w < 1 or h < 1:
        raise ValueError(f"a picture of {w} x {h} pixels")
    note = img.note = 1 if img.format == "PNG" and "exif" not in img.info else img.getexif().get(0x0112, 1)
    return img, ((h, w) if note in (5, 6, 7, 8) else (w, h))


def as_seen(img):
    """Turned upright as open_image has decided (a note that only Pillow finds, behind the pixels of a PNG or in its XMP, does not count: the prompt has the other
    size), 8 bits a value: Pillow cuts 16-bit greys off at 255, which leaves a white page"""
    if (img.note if hasattr(img, "note") else img.getexif().get(0x0112, 1)) != 1:
        img = ImageOps.exif_transpose(img)
    if img.mode.startswith("I"):
        a = np.asarray(img)
        if a.size and a.max() > 255:
            img = Image.fromarray(np.clip((a.astype(np.float32) + 128) / 257, 0, 255).astype(np.uint8))
    return img


def on_white(img):
    """RGB; what is transparent becomes white: the black letters of a page without a background would stand on black otherwise"""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        img = Image.new("RGBA", rgba.size, "WHITE")
        img.paste(rgba, (0, 0), rgba)
    return img.convert("RGB")
