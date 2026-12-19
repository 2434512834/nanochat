"""Compatibility import for nanochat.attention.gdn."""
import sys
from nanochat.attention import gdn

sys.modules[__name__] = gdn
