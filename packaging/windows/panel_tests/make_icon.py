"""Writes payload/panel/qengine.ico (the shortcut icon) from the same drawing as static/icon.svg. Needs Pillow.
Usage: python3 packaging/windows/panel_tests/make_icon.py"""
import os
from PIL import Image, ImageDraw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "payload", "panel", "qengine.ico")


def draw(n):
    s = n * 4                       # draw large, scale down (smooth edges)
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = s / 64
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=14 * k, fill=(47, 111, 222, 255))
    d.ellipse([(31 - 15) * k, (30 - 15) * k, (31 + 15) * k, (30 + 15) * k], outline=(255, 255, 255, 255), width=int(7 * k))
    d.line([38 * k, 37 * k, 50 * k, 50 * k], fill=(255, 255, 255, 255), width=int(7 * k))
    r = 3.5 * k
    d.ellipse([50 * k - r, 50 * k - r, 50 * k + r, 50 * k + r], fill=(255, 255, 255, 255))
    return im.resize((n, n), Image.LANCZOS)


big = draw(256)
big.save(OUT, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("wrote", os.path.normpath(OUT), os.path.getsize(OUT), "bytes")
