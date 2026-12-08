import unittest

from nanochat.runtime.schedules import (
    apply_lr_multiplier,
    bounded_warmup_steps,
    cosine_warmup_warmdown_multiplier,
    fractional_warmup_warmdown_multiplier,
    linear_warmup_warmdown_multiplier,
    scheduled_token_span,
    steps_for_token_budget,
    token_clock_muon_momentum,
    token_clock_warmup_warmdown_multiplier,
    warmdown_steps_for_horizon,
    warmup_decay_multiplier,
)


class TrainingScheduleTests(unittest.TestCase):
    def test_hard_token_budget_stops_before_an_unaffordable_update(self):
        schedule = [(0, 32), (1, 64)]
        for budget, expected in ((31, 0), (32, 1), (95, 1), (96, 2), (159, 2), (160, 3)):
            with self.subTest(budget=budget):
                self.assertEqual(
                    steps_for_token_budget(budget, schedule, 32, hard_limit=True), expected
                )
        self.assertEqual(steps_for_token_budget(159, schedule, 32), 3)

    def test_base_four_step_regression(self):
        steps = 4
        warmdown = warmdown_steps_for_horizon(steps, 0.65)
        warmup = bounded_warmup_steps(steps, 0.65, 100)
        actual = [
            token_clock_warmup_warmdown_multiplier(i, steps, warmup, warmdown, 0.05, [], 1024)
            for i in range(steps)
        ]
        for value, expected in zip(actual, [1.0, 1.0, 0.525, 0.05], strict=True):
            self.assertAlmostEqual(value, expected)

    def test_constant_tokens_match_step_clock_for_both_curves(self):
        for total, warmup, warmdown in ((1, 1, 0), (4, 1, 3), (5, 2, 1), (9, 3, 4)):
            for cosine in (False, True):
                fn = cosine_warmup_warmdown_multiplier if cosine else linear_warmup_warmdown_multiplier
                for step in range(total):
                    with self.subTest(total=total, cosine=cosine, step=step):
                        actual = token_clock_warmup_warmdown_multiplier(
                            step, total, warmup, warmdown, 0.05, [], 1024, cosine=cosine
                        )
                        self.assertAlmostEqual(actual, fn(step, total, warmup, warmdown, 0.05))

    def test_variable_batch_counts_tail_tokens_and_endpoints(self):
        schedule = [(0, 1024), (2, 2048), (4, 4096)]
        self.assertEqual(scheduled_token_span(schedule, 3, 6, 1024), 10240)
        values = [
            token_clock_warmup_warmdown_multiplier(i, 6, 2, 3, 0.05, schedule, 1024)
            for i in range(6)
        ]
        for actual, expected in zip(values, [0.5, 1, 1, 1, 0.525, 0.05], strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(token_clock_muon_momentum(3, 6, 2, 3, schedule, 1024), 0.97)
        self.assertAlmostEqual(token_clock_muon_momentum(5, 6, 2, 3, schedule, 1024), 0.90)
        unequal_decay = [(0, 1024), (2, 2048), (5, 4096)]
        self.assertAlmostEqual(
            token_clock_warmup_warmdown_multiplier(4, 6, 2, 3, 0.05, unequal_decay, 1024),
            (2 / 3) + (1 / 3) * 0.05,
        )
        self.assertAlmostEqual(
            token_clock_muon_momentum(4, 6, 2, 3, unequal_decay, 1024),
            0.97 * (2 / 3) + 0.90 * (1 / 3),
        )

    def test_resume_uses_absolute_optimizer_step(self):
        schedule = [(0, 1024), (3, 2048), (5, 4096)]

        def lr(step):
            return token_clock_warmup_warmdown_multiplier(step, 8, 2, 3, 0.05, schedule, 1024)

        full = [lr(step) for step in range(8)]
        self.assertEqual(full[:4] + [lr(step) for step in range(4, 8)], full)

    def test_sft_short_run_endpoints(self):
        for total, expected in ((1, [1]), (2, [1, 0]), (3, [1, 1, 0]), (4, [1, 1, 2 / 3, 0])):
            for step, expected_value in enumerate(expected):
                progress = 1 if total == 1 else step / (total - 1)
                actual = fractional_warmup_warmdown_multiplier(
                    progress,
                    init_fraction=1,
                    warmup_fraction=0,
                    warmdown_fraction=0.5,
                    final_fraction=0,
                    single_step=total == 1,
                )
                self.assertAlmostEqual(actual, expected_value)

    def test_rl_short_run_endpoints(self):
        self.assertAlmostEqual(warmup_decay_multiplier(0, 1, 0.05, 0.05, 0), 0.05)
        self.assertAlmostEqual(warmup_decay_multiplier(0, 2, 0.05, 0.05, 0), 0.05)
        self.assertAlmostEqual(warmup_decay_multiplier(1, 2, 0.05, 0.05, 0), 0)

    def test_applies_actual_parameter_group_lrs(self):
        groups = [{"initial_lr": 0.01, "lr": 99}, {"initial_lr": 0.02, "lr": 99}]
        self.assertEqual(apply_lr_multiplier(groups, 0.5), [0.005, 0.01])
        self.assertEqual([group["lr"] for group in groups], [0.005, 0.01])
        self.assertEqual(apply_lr_multiplier(groups, 0.0), [0.0, 0.0])
        critic = [{"base_lr": 0.004}]
        self.assertEqual(apply_lr_multiplier(critic, 0.5, base_key="base_lr"), [0.002])
