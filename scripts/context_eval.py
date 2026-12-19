"""Compatibility entry point for eval.context_eval."""
from eval import redirect

redirect(__name__, "context_eval")
