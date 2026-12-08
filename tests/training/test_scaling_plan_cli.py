import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import nanochat.runtime
from scripts.base.scaling_plan import main


class ScalingPlanCLITests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan = self.root / "plan.json"
        self.plan.write_text('{"plan": true}', encoding="utf-8")
        self.rows = self.root / "rows.jsonl"
        self.rows.write_text('{"record": 1}\n', encoding="utf-8")
        self.output = self.root / "output"
        self.planner = Mock()
        planner_patch = patch.object(nanochat.runtime, "scaling_plan", self.planner, create=True)
        planner_patch.start()
        self.addCleanup(planner_patch.stop)

    def run_command(self, command, *options):
        return main([command, *(str(option) for option in options), "--output", str(self.output)])

    def test_build_and_render_launcher(self):
        self.planner.build_scaling_plan.return_value = {"plan": "generated"}
        self.assertEqual(self.run_command("build", "--config", self.plan), 0)
        self.planner.build_scaling_plan.assert_called_once_with({"plan": True})
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), {"plan": "generated"})
        self.planner.shell_script_for_plan.return_value = "#!/usr/bin/env bash\n"
        self.output = self.root / "launcher.sh"
        self.assertEqual(self.run_command("launcher", "--plan", self.plan), 0)
        self.assertEqual(self.output.read_bytes(), b"#!/usr/bin/env bash\n")

    def test_validate_prints_fingerprint_without_writing_output(self):
        self.planner.validate_scaling_plan.return_value = {"plan_fingerprint": "bound", "runs": [{}]}
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(["validate", "--plan", str(self.plan)]), 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"plan_fingerprint": "bound", "runs": 1})
        self.assertFalse(self.output.exists())

    def test_collect_uses_snapshot_identity_and_writes_one_jsonl_row(self):
        self.planner.scaling_result_from_profile.return_value = {"status": "completed"}
        status = self.run_command(
            "collect-profile", "--plan", self.plan, "--profile", self.rows, "--run-id", "p1"
        )
        self.assertEqual(status, 0)
        args, kwargs = self.planner.scaling_result_from_profile.call_args
        self.assertEqual(args, ({"plan": True},))
        self.assertEqual(kwargs["run_id"], "p1")
        self.assertEqual(kwargs["rows"], [{"record": 1}])
        self.assertEqual(Path(kwargs["profile_identity"]["path"]), self.rows.resolve())
        self.assertTrue(kwargs["profile_identity"]["sha256"].startswith("sha256:"))
        self.assertEqual(self.output.read_text(encoding="utf-8").splitlines(), ['{"status": "completed"}'])

    def test_aggregate_writes_blocked_report_and_returns_nonzero(self):
        report = {"result_gate": {"curve_claim_allowed": False}, "failure_count": 1}
        self.planner.aggregate_scaling_results.return_value = report
        self.assertEqual(self.run_command("aggregate", "--plan", self.plan, "--results", self.rows), 1)
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), report)

    def test_rejects_duplicate_json_keys_without_writing_output(self):
        self.rows.write_text('{"record": 1, "record": 2}\n', encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
            self.run_command("aggregate", "--plan", self.plan, "--results", self.rows)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("rows.jsonl:1", stderr.getvalue())
        self.assertFalse(self.output.exists())
        self.planner.aggregate_scaling_results.assert_not_called()

    def test_rejects_output_aliasing_an_input(self):
        original = self.plan.read_bytes()
        self.output = self.plan
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.run_command("launcher", "--plan", self.plan)
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(self.plan.read_bytes(), original)
