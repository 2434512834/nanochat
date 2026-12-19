"""Compatibility import for nanochat.attention.qsa."""
import sys
from nanochat.attention import qsa

sys.modules[__name__] = qsa
