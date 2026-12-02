"""Compatibility entry point for scripts.data_cleaning.prepare_pretrain_data."""

import importlib
import runpy
import sys


if __name__ == "__main__":
    runpy.run_module("scripts.data_cleaning.prepare_pretrain_data", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("scripts.data_cleaning.prepare_pretrain_data")
