"""Compatibility import for nanochat.attention.dsa."""
import sys
from nanochat.attention import dsa

sys.modules[__name__] = dsa
