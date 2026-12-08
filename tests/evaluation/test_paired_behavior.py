import copy
import json
import tempfile
import unittest
from pathlib import Path

from nanochat.fingerprints import canonical_json_sha256, file_snapshot_identity
from scripts.evaluation.paired_behavior import main
from tasks.sft.paired_behavior import compare_paired_behavior


def digest(letter):
    return "sha256:" + letter * 64


def behavior(values, letter, suite_sha=digest("b")):
    suite = {"sha256": suite_sha, "schema": "nanochat.behavior_eval.v1"}
    return {
        "schema": suite["schema"], "suite_config": suite,
        "eval_suite_fingerprint": canonical_json_sha256(suite),
        "tokenizer_fingerprint": digest("a"), "seed": 42,
        "inference_config": {"max_new_tokens": 8},
        "resolved_checkpoint": {"source": "base", "model_tag": letter, "step": 1,
                                "checkpoint_sha256": digest(letter)},
        "metrics": {"accuracy": sum(values) / len(values)},
        "sample_counts": {"accuracy": len(values)},
        "cases": [{"id": str(i), "kind": "exact_copy", "result": {"accuracy": value}}
                  for i, value in enumerate(values)],
    }


class PairedBehaviorTests(unittest.TestCase):
    def test_reorders_rows_and_counts_discordant_pairs(self):
        baseline = behavior([False] * 8 + [True] * 2, "c")
        candidate = behavior([True] * 8 + [False] * 2, "d")
        candidate["cases"].reverse()
        result = compare_paired_behavior(baseline, candidate, suite_sha256=digest("b"),
                                         suite_case_kinds={str(i): "exact_copy" for i in range(10)})
        row = result["metrics"]["accuracy"]
        self.assertEqual((row["false_to_true"], row["true_to_false"]), (8, 2))
        self.assertEqual(row["delta"], 0.6)
        self.assertAlmostEqual(row["mcnemar_exact_p_value"], 0.109375)

    def test_fail_closed_on_mismatched_protocol_or_coverage(self):
        baseline = behavior([False, True], "c")
        candidate = behavior([True, True], "d")
        for field, value in (("tokenizer_fingerprint", digest("e")), ("seed", 43),
                             ("inference_config", {"max_new_tokens": 16}),
                             ("sample_counts", {"accuracy": 1}),
                             ("cases", [candidate["cases"][0]] * 2)):
            with self.subTest(field=field):
                changed = copy.deepcopy(candidate)
                changed[field] = value
                with self.assertRaises(ValueError):
                    compare_paired_behavior(baseline, changed, suite_sha256=digest("b"),
                                            suite_case_kinds={"0": "exact_copy", "1": "exact_copy"})
        with self.assertRaisesRegex(ValueError, "case coverage"):
            compare_paired_behavior(baseline, candidate, suite_sha256=digest("b"),
                                    suite_case_kinds={"0": "exact_copy"})
        with self.assertRaisesRegex(ValueError, "kind differs"):
            compare_paired_behavior(baseline, candidate, suite_sha256=digest("b"),
                                    suite_case_kinds={"0": "reasoning", "1": "exact_copy"})

    def test_cli_records_report_fingerprints_and_no_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite, baseline, candidate, output = (root / name for name in ("suite", "base", "sft", "out"))
            suite.write_text('{"id":"0","kind":"exact_copy"}\n', encoding="utf-8")
            sha = file_snapshot_identity(suite)["sha256"]
            baseline.write_text(json.dumps(behavior([False], "c", sha)), encoding="utf-8")
            candidate.write_text(json.dumps(behavior([False], "d", sha)), encoding="utf-8")
            self.assertEqual(main(["--baseline", str(baseline), "--candidate", str(candidate),
                                   "--suite", str(suite), "--output", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["baseline_report"]["report_file_sha256"], file_snapshot_identity(baseline)["sha256"])
            self.assertEqual(report["metrics"]["accuracy"]["holm_adjusted_p_value"], 1.0)
