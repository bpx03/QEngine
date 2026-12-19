"""Moved to server/features/think_budget.py; `import think_budget` (old scripts and tests) gets that same module object."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("features.think_budget")
