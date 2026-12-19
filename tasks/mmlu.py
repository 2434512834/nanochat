"""Compatibility entry point for eval.mmlu."""
from eval import redirect

redirect(__name__, "mmlu")
