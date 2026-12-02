"""Compatibility entry point for scripts.evaluation.process_supervision_audit."""

import importlib
import runpy
import sys


if __name__ == "__main__":
    runpy.run_module("scripts.evaluation.process_supervision_audit", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("scripts.evaluation.process_supervision_audit")
