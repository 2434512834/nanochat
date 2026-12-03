import unittest

from nanochat.post_training.rl_context import validate_rollout_context


class RolloutContextTests(unittest.TestCase):
    def test_accepts_exact_boundary(self):
        for prompt, completion, context in ((1, 32, 32), (12, 21, 32), (32, 1, 32)):
            with self.subTest(prompt=prompt, completion=completion, context=context):
                validate_rollout_context(prompt, completion, context, source="train[0]")

    def test_rejects_overflow_with_source(self):
        for prompt, completion, context in ((12, 22, 32), (33, 1, 32), (1, 256, 32)):
            with self.subTest(prompt=prompt, completion=completion, context=context):
                with self.assertRaisesRegex(ValueError, r"val\[3\].*policy context is 32"):
                    validate_rollout_context(prompt, completion, context, source="val[3]")

    def test_requires_positive_sizes(self):
        for prompt, completion, context in ((0, 1, 32), (1, 0, 32), (1, 1, 0)):
            with self.subTest(prompt=prompt, completion=completion, context=context):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    validate_rollout_context(prompt, completion, context, source="train[0]")
