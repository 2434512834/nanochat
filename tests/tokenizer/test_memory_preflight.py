import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.tokenizer.tok_train_validation import (
    GIB,
    native_training_memory_limit,
    tokenizer_training_resource_preflight,
)


@patch("scripts.tokenizer.tok_train_validation._cgroup_memory_headroom", return_value=None)
class MemoryPreflightTests(unittest.TestCase):
    def test_small_positive_budget_cannot_disable_limit(self, _):
        for byte_count in (0.5, 1, 1.99):
            with self.subTest(byte_count=byte_count), self.assertRaisesRegex(ValueError, "2 bytes"):
                tokenizer_training_resource_preflight(memory_budget_gib=byte_count / GIB)

    def test_explicit_zero_and_valid_limits(self, _):
        for byte_count, expected in ((0, None), (2, 1), (GIB, 966367641)):
            with self.subTest(byte_count=byte_count):
                report = tokenizer_training_resource_preflight(memory_budget_gib=byte_count / GIB)
                self.assertEqual(native_training_memory_limit(report), expected)

    def test_zero_automatic_budget_cannot_disable_limit(self, _):
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=0)):
            with self.assertRaisesRegex(ValueError, "Available RAM"):
                tokenizer_training_resource_preflight()
