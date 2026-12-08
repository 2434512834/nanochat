import unittest

from nanochat.runtime.scaling_plan import _completed_profile_step, _normalize_training


class ScalingEvidenceTests(unittest.TestCase):
    def test_complete_training_horizon(self):
        end = {"final_step": 100, "early_stop_triggered": False}
        self.assertEqual(_completed_profile_step(end, {"training_horizon_steps": 100}), 100)

    def test_rejects_interrupted_or_incomplete_profile(self):
        for final_step, early_stopped in [(99, False), (100, True), (100, None)]:
            with self.subTest(final_step=final_step, early_stopped=early_stopped):
                end = {"final_step": final_step, "early_stop_triggered": early_stopped}
                with self.assertRaisesRegex(ValueError, "did not complete"):
                    _completed_profile_step(end, {"training_horizon_steps": 100})

    def test_extra_arguments_cannot_override_bound_option_through_abbreviation(self):
        for extra_args in [["--num-iter=5"], ["--data-dir", "/other"], ["--"]]:
            with self.subTest(extra_args=extra_args):
                with self.assertRaisesRegex(ValueError, "may not override"):
                    _normalize_training({"extra_args": extra_args})
        self.assertEqual(
            _normalize_training({"extra_args": ["--warmup-steps", "20"]})["extra_args"],
            ["--warmup-steps", "20"],
        )
