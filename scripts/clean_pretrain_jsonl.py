"""Compatibility entry point for scripts.data_cleaning.clean_pretrain_jsonl."""

import importlib
import runpy
import sys


if __name__ == "__main__":
    runpy.run_module("scripts.data_cleaning.clean_pretrain_jsonl", run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module("scripts.data_cleaning.clean_pretrain_jsonl")
