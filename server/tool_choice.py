"""Moved to server/features/tool_choice.py; `import tool_choice` (old scripts and tests) gets that same module object."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("features.tool_choice")
