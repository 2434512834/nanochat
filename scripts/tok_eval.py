"""Compatibility entry point for eval.tok_eval."""
from eval import redirect

redirect(__name__, "tok_eval")
