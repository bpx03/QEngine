"""Moved to server/features/grammar.py; `import grammar` (old scripts and tests) gets that same module object."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("features.grammar")
