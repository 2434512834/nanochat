"""BASE/SFT share the Nanochat BASE update-grid schedule."""

import unittest
from pathlib import Path

from nanochat.training_routes.lr_schedule import effective_update_steps, get_lr_multiplier, optimizer_lr_multiplier


class SharedLearningRateScheduleTests(unittest.TestCase):
    def test_warmup_constant_warmdown_and_endpoint(self):
        curve = [get_lr_multiplier(i, 10, 2, .4, .1) for i in range(11)]
        self.assertEqual(curve[:3], [.5, 1., 1.])
        self.assertEqual(curve[2:7], [1.] * 5)
        for actual, expected in zip(curve[7:], (.775, .55, .325, .1)):
            self.assertAlmostEqual(actual, expected)

    def test_group_peaks_share_one_multiplier(self):
        peaks = [.3, .008, .02, .5]
        for step in range(11):
            multiplier = get_lr_multiplier(step, 10, 2, .4, .1)
            rates = [peak * multiplier for peak in peaks]
            for rate, peak in zip(rates, peaks):
                self.assertAlmostEqual(rate / peak, multiplier)

    def test_short_and_zero_phases(self):
        self.assertEqual(get_lr_multiplier(0, 1, 40, 0, .05), 1.)
        self.assertEqual(get_lr_multiplier(1, 1, 40, 0, .05), 1.)
        self.assertEqual(get_lr_multiplier(0, 1, 40, 1, .05), 1.)
        self.assertEqual(get_lr_multiplier(1, 1, 40, 1, .05), .05)
        self.assertEqual(get_lr_multiplier(0, 5, 0, 0, 0), 1.)
        with self.assertRaises(ValueError):
            get_lr_multiplier(-1, 5, 0, 0, 0)

    def test_resume_starts_at_next_committed_step_for_both_stages(self):
        for total, committed in ((8, 3), (5, 2)):
            full = [optimizer_lr_multiplier(i, total, 2, .5, .1) for i in range(total)]
            resumed = [optimizer_lr_multiplier(i, total, 2, .5, .1)
                       for i in range(committed, total)]
            self.assertEqual(resumed, full[committed:])
            self.assertEqual(full[-1], .1)

    def test_zero_based_updates_apply_the_terminal_rate_only_with_warmdown(self):
        self.assertEqual([optimizer_lr_multiplier(i, 2, 0, .5, 0.) for i in range(2)], [1., 0.])
        self.assertEqual(optimizer_lr_multiplier(0, 1, 40, 1., 0.), 1.)
        self.assertEqual(optimizer_lr_multiplier(3, 4, 2, 0., 0.), 1.)
        with self.assertRaises(ValueError):
            optimizer_lr_multiplier(4, 4, 2, .5, 0.)

    def test_sft_epoch_budget_counts_effective_windows(self):
        self.assertEqual(effective_update_steps([[2, 0, 3], [0, 0]], 1), 2)
        self.assertEqual(effective_update_steps([[2, 0, 3], [0, 0]], 2), 2)
        self.assertEqual(effective_update_steps([[0, 0]], 2), 0)

    def test_entrypoints_call_shared_function_without_old_switches(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("base_train", "chat_sft"):
            source = (root / "scripts" / f"{name}.py").read_text(encoding="utf-8")
            self.assertIn("from nanochat.training_routes.lr_schedule import", source)
            self.assertIn("optimizer_lr_multiplier(step,", source)
            self.assertNotIn("args.lr_phases", source)
            self.assertNotIn("args.lr_decay", source)
            self.assertNotIn("args.init_lr_frac", source)
            self.assertNotIn("args.warmup_ratio", source)
        cli = (root / "scripts" / "training_cli.py").read_text(encoding="utf-8")
        for option in ("--lr-phases", "--lr-decay", "--init-lr-frac", "--warmup-ratio"):
            self.assertNotIn(f'parser.add_argument("{option}"', cli)
        sft = (root / "scripts" / "chat_sft.py").read_text(encoding="utf-8")
        self.assertIn('resume_meta.get("lr_total_steps") != lr_total_steps', sft)


if __name__ == "__main__":
    unittest.main()
