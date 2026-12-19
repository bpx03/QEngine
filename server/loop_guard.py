"""Moved to server/features/loop_guard.py; `import loop_guard` (old scripts and tests) gets that same module object."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("features.loop_guard")
