"""Compatibility entry point for scripts.evaluation.tok_eval_gate."""

import importlib
import runpy
import sys


if __name__ == "__main__":
    runpy.run_module("scripts.evaluation.tok_eval_gate", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("scripts.evaluation.tok_eval_gate")
