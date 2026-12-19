"""Unified evaluation package. Legacy imports resolve to the same module object."""
import importlib
import runpy
import sys


def redirect(name, target):
    if name == "__main__":
        runpy.run_module("eval." + target, run_name="__main__")
    else:
        sys.modules[name] = importlib.import_module("eval." + target)
