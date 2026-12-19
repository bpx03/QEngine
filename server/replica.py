"""Moved to server/core/replica.py; `import replica` (old scripts and tests) gets that same module object."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("core.replica")
