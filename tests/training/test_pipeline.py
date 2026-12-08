import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanochat.pipeline.config import MODULES, validate
from nanochat.pipeline.state import lease
from scripts.pipeline.__main__ import main


def stage(args=None, inputs=None):
    return {"type": "evaluation", "inputs": inputs or {}, "outputs": {"result": "work/result"},
            "args": args or ["@output:result"]}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "config.json"

    def config(self, stages):
        result = {"schema": "nanochat.pipeline.v1", "stages": stages}
        self.path.write_text(json.dumps(result), encoding="utf-8")
        return result

    def test_graph_rejects_cycles_and_duplicate_artifacts(self):
        a = stage(inputs={"from_b": "b.result"})
        b = stage(inputs={"from_a": "a.result"})
        with self.assertRaisesRegex(ValueError, "multiple producers"):
            validate(self.config({"a": a, "b": b}))
        b["outputs"]["result"] = "work/other"
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate(self.config({"a": a, "b": b}))

    def test_dry_run_does_not_create_state(self):
        root = self.root / "runs"
        self.config({"a": stage()})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["run", "--dry-run", "--config", str(self.path),
                                   "--root", str(root), "--run-id", "smoke"]), 0)
        self.assertFalse(root.exists())

    def test_graph_rejects_artifact_directories_used_as_files(self):
        second = stage()
        for path, message in (("work", "inside work/"), ("work/result/child", "artifact paths overlap")):
            with self.subTest(path=path):
                second["outputs"]["result"] = path
                with self.assertRaisesRegex(ValueError, message):
                    validate(self.config({"first": stage(), "second": second}))

    @unittest.skipUnless(os.name == "posix", "executor uses a POSIX process-group lease")
    def test_real_process_dag_and_committed_output_verification(self):
        fixture = self.root / "pipeline_fixture.py"
        fixture.write_text(
            "from pathlib import Path\nimport sys\n"
            "out = Path(sys.argv[-1])\n"
            "out.write_text(Path(sys.argv[1]).read_text() + 'b' if len(sys.argv) == 3 else 'a')\n",
            encoding="utf-8",
        )
        second = stage(["@input:first", "@output:result"], {"first": "a.result"})
        second["outputs"]["result"] = "work/second"
        self.config({"b": second, "a": stage()})
        common = ["--root", str(self.root), "--run-id", "run"]
        with patch.dict(MODULES, {"evaluation": "pipeline_fixture"}), patch.dict(
            os.environ, {"PYTHONPATH": str(self.root)}
        ):
            self.assertEqual(main(["run", "--config", str(self.path), *common]), 0)
            result = self.root / "run/work/second"
            self.assertEqual(result.read_text(), "ab")
            self.assertEqual(main(["resume", *common]), 0)
            self.assertEqual(len(list((self.root / "run/logs").iterdir())), 2)
            result.write_text("tampered")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["resume", *common])

    @unittest.skipUnless(os.name == "posix", "executor uses a POSIX lease")
    def test_second_executor_cannot_take_the_lease(self):
        with lease(self.root):
            with self.assertRaisesRegex(ValueError, "still has an executor"):
                with lease(self.root):
                    self.fail("lease was granted twice")
