"""The QEngine panel. hw.py, hub.py and models.json are shared with the setup wizard of Linux and live in tools/setup; build_package.sh copies them
into the package (hw.py, hub.py here, models.json beside this folder). Run from the source tree, they are taken from there."""
import os

_SHARED = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5, "tools", "setup"))
if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hw.py")) and os.path.isdir(_SHARED):
    __path__.append(_SHARED)
