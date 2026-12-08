import random
import unittest

from tasks.sft_mixture_config import (
    WeightedTaskMixture, normalize_mixture_config, resolve_weighted_mixture_plan,
)


class SFTMixtureWeightsTests(unittest.TestCase):
    def test_rejects_invalid_or_unrepresentable_sampling_distributions(self):
        for weights, message in (
            ([1e308, 1e308], "sum must be positive and finite"),
            ([1.0, float("nan")], "must be positive and finite"),
            ([1.0, float("inf")], "must be positive and finite"),
            ([1.0, 1e-200], "distinct finite sampling interval"),
        ):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, message):
                WeightedTaskMixture([["a"], ["b"]], weights)

    def test_plan_fails_before_producing_misleading_fractions(self):
        entries = [{"task": "local_sft", "path": path, "repeat": 1, "weight": 1e308} for path in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "target mixture weights sum"):
            resolve_weighted_mixture_plan(entries, [["a"], ["b"]], weight_unit="examples")
        with self.assertRaisesRegex(ValueError, "train target mixture weights sum"):
            normalize_mixture_config({"train": entries})

    def test_normal_seeded_sampling_keeps_existing_order(self):
        tasks = [["a1", "a2"], ["b1", "b2", "b3"]]
        mixture = WeightedTaskMixture(tasks, [1.25, 3.75], epoch_size=200, seed=44)
        expected = []
        for index in range(200):
            rng = random.Random(44 + index)
            chosen = tasks[int(rng.random() * 5.0 >= 1.25)]
            expected.append(chosen[rng.randrange(len(chosen))])
        self.assertEqual([mixture[i] for i in range(len(mixture))], expected)

    def test_effective_token_fractions_and_sampling_fractions_differ(self):
        entries = [{"task": "local_sft", "path": path, "repeat": 1, "weight": 1.0} for path in ("a", "b")]
        weights, plan = resolve_weighted_mixture_plan(
            entries, [[2], [8]], weight_unit="effective_tokens", effective_token_counter=int,
        )
        self.assertEqual(weights, [0.5, 0.125])
        self.assertEqual([row["expected_sample_fraction"] for row in plan["sources"]], [0.8, 0.2])
        self.assertEqual([row["expected_effective_token_fraction"] for row in plan["sources"]], [0.5, 0.5])

    def test_subnormal_boundary_does_not_index_past_the_last_source(self):
        mixture = WeightedTaskMixture([["a"]], [5e-324], epoch_size=30)
        self.assertEqual([mixture[i] for i in range(len(mixture))], ["a"] * 30)
