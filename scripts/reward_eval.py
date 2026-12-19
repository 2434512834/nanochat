"""Compatibility entry point for eval.reward_eval."""
from eval import redirect

redirect(__name__, "reward_eval")
