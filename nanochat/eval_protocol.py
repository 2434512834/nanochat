"""Compatibility entry point for eval.eval_protocol."""
from eval import redirect

redirect(__name__, "eval_protocol")
