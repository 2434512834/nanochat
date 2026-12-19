"""Compatibility entry point for eval.loss_eval."""
from eval import redirect

redirect(__name__, "loss_eval")
