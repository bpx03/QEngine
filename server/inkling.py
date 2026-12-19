"""Moved to server/formats/inkling.py; `import inkling` (old scripts and tests) gets that same module object."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("formats.inkling")
