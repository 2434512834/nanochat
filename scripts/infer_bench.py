"""Compatibility entry point for eval.infer_bench."""
from eval import redirect

redirect(__name__, "infer_bench")
