"""CPU test [vision-floor] (PR #144, rebased onto 2.5.0): the --min-image-pixels floor in smart_resize.

The cap stays the hard limit: a floor at or above the cap never upscales past it — when the floor's
patch rounding (ceil to patch multiples) would pass the cap, the result rounds down instead (review
point 3). Floor below the cap: a sub-floor image upscales to at least the floor area. No floor: the
geometry passes through untouched. No GPU, no model files.
Usage: <server venv>/bin/python tests/test_vision_floor.py"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "server"))
from vision import VisionEncoder  # noqa: E402  (the compat stub re-exports features.vision)

fails = []


def check(c, what):
    print(("PASS " if c else "FAIL ") + what)
    if not c:
        fails.append(what)


def enc(min_pixels, max_pixels, patch=16, merge=2):
    v = VisionEncoder.__new__(VisionEncoder)  # (no weights: resize only needs the geometry attrs)
    v.patch, v.merge = patch, merge
    v.min_pixels, v.max_pixels = min_pixels, max_pixels
    v.n_floored = 0
    return v


CAP = 4 * 1024 * 1024    # the default --max-image-pixels
FLOOR = 2048 * 1152      # the lane's stamp: 2.36 MPix

# 1. floor below the cap: a glyph-class 100x100 render (10K px) upscales to at least the floor area
v = enc(FLOOR, CAP)
h, w = v.smart_resize(100, 100)
check(h * w >= FLOOR, f"floor below cap: 100x100 -> {h}x{w} = {h * w} >= floor {FLOOR}")
check(h * w <= CAP, f"floor below cap: result {h * w} within cap {CAP}")

# 2. floor == cap: the ceil rounding overshoots the cap (1980x1980: beta ~1.0345, ceil -> 2080x2080
#    = 4.33 MPix > 4.19 MPix); it must round down instead -> 2048x2048 = exactly the cap
v = enc(CAP, CAP)
h, w = v.smart_resize(1980, 1980)
check(h * w <= CAP, f"floor == cap: 1980x1980 -> {h}x{w} = {h * w} <= cap {CAP} (ceil would overshoot)")
check(h * w >= FLOOR, f"floor == cap: result {h * w} still >= a sane floor {FLOOR}")

# 3. floor above the cap: the constructor clamp lands it on the cap, so this behaves as case 2
v = enc(min(64 * 1024 * 1024, CAP), CAP)
h, w = v.smart_resize(100, 100)
check(h * w <= CAP, f"floor above cap (clamped to cap): 100x100 -> {h}x{w} = {h * w} <= cap {CAP}")

# 4. image above the cap: the downscale branch holds, the floor is irrelevant
v = enc(FLOOR, CAP)
h, w = v.smart_resize(8000, 8000)
check(h * w <= CAP, f"over-cap image: 8000x8000 -> {h}x{w} = {h * w} <= cap {CAP}")

# 5. no floor in play (pack default small): an ordinary image passes through untouched
v = enc(256 * 256, CAP)
h, w = v.smart_resize(1024, 1024)
check((h, w) == (1024, 1024), f"no-floor image untouched: 1024x1024 -> {h}x{w}")

# 6. the floor counter (review point 2's stats count): floor-branch upscales count, the other
# branches don't (1600x1600 = 2.56 MPix sits above the floor and below the cap: untouched)
v = enc(FLOOR, CAP)
v.smart_resize(100, 100)
v.smart_resize(100, 100)
v.smart_resize(1600, 1600)
v.smart_resize(8000, 8000)
check(v.n_floored == 2, f"floor counter: the 2 floor-upscales counted, got {v.n_floored}")

# 7. very thin images: the shorter side is one patch already, so the longer one gives way (both branches)
for fl, hw in ((FLOOR, (1, 20000)), (FLOOR, (20000, 1)), (256 * 256, (1, 1000000))):
    h, w = enc(fl, CAP).smart_resize(*hw)
    check(h * w <= CAP and min(h, w) >= 32, f"thin image: {hw[0]}x{hw[1]} -> {h}x{w} = {h * w} <= cap {CAP}")

print("test_vision_floor:", "ALL-PASS" if not fails else f"{len(fails)} FAILURES")
sys.exit(1 if fails else 0)
