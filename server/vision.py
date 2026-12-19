"""Moved to server/features/vision.py; `import vision` (old scripts and tests) gets that same module object."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("features.vision")
