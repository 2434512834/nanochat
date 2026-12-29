"""Run SFT in subprocesses with live input mutations at terminal boundaries."""

import json
from pathlib import Path

import pytest

from nanochat.checkpoint_manager import find_last_step, load_checkpoint_with_tokenizer
import test_sft_trajectory as trajectory
from tokenizer_test_helpers import make_tokenizer


_MUTATE_INPUT = """
import os
from pathlib import Path

mutation_path = Path(os.environ['SFT_MUTATION_PATH'])
mutation_phase = os.environ['SFT_MUTATION_PHASE']

def mutate_input():
    if mutation_path.suffix == '.parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = pq.read_table(mutation_path).to_pylist()
        rows[-1]['turns'][-1] += ' mutated during the run'
        staged = mutation_path.with_suffix('.staged')
        pq.write_table(pa.Table.from_pylist(rows), staged, row_group_size=4)
        staged.replace(mutation_path)
    else:
        with mutation_path.open('ab') as snapshot:
            snapshot.write(b'\\n')

if mutation_phase in ('after_update', 'after_admission'):
    from nanochat.run_identity import RunRecorder

    original_log = RunRecorder.log
    def log_with_mutation(self, event, **fields):
        original_log(self, event, **fields)
        if (mutation_phase == 'after_update' and event == 'update' and fields['step'] == 2
                or mutation_phase == 'after_admission' and event == 'started'):
            mutate_input()
    RunRecorder.log = log_with_mutation
else:
    from eval import loss_eval

    original_evaluate = loss_eval.evaluate_sft_metrics
    def evaluate_with_mutation(*args, **kwargs):
        metrics = original_evaluate(*args, **kwargs)
        if kwargs.get('task_for_index') is None:
            mutate_input()  # Terminal test scoring just finished.
        return metrics
    loss_eval.evaluate_sft_metrics = evaluate_with_mutation
"""


@pytest.mark.parametrize(("source", "phase"), [
    ("train", "after_update"), ("test", "after_update"),
    ("val", "after_test"), ("tokenizer", "after_test"),
])
def test_terminal_sft_rejects_changed_inputs_without_losing_checkpoint(tmp_path, monkeypatch, source, phase):
    args, root, _ = trajectory._prepare_run(tmp_path, False, splits=("train", "val", "test"))
    parent, _ = trajectory.train_verified_base_parent(root, "formal-parent", make_tokenizer(merges=False), monkeypatch)
    args = [arg for arg in args if not arg.startswith("--model-step=")]
    args += ["--init-model-tag=formal-parent", "--model-step=1", f"--init-checkpoint-id={parent['checkpoint_id']}",
             "--sft-test-tokens=64"]
    if source == "tokenizer":
        metadata = json.loads((Path(parent["dir"]) / "meta_000001.json").read_bytes())
        path = Path(parent["dir"]) / "tokenizers" / f"{metadata['tokenizer']['sha256']}.json"
    else:
        path = tmp_path / "data" / source / "tiny.parquet"
    initial = path.read_bytes()

    with monkeypatch.context() as scenario:
        scenario.setattr(trajectory, "_RUN_SFT", _MUTATE_INPUT + trajectory._RUN_SFT)
        scenario.setenv("SFT_MUTATION_PATH", str(path))
        scenario.setenv("SFT_MUTATION_PHASE", phase)
        result = trajectory._run(args, root)
    assert result.returncode == 1, result.stdout + result.stderr
    assert path.read_bytes() != initial
    directory = root / "chatsft_checkpoints" / "trajectory"
    labels = json.loads((directory / "labels.json").read_bytes())
    assert labels["latest"]["step"] == 2 and "final" not in labels
    report = json.loads((directory / "sft_eval_000002.json").read_bytes())
    assert report["status"] == "evaluation_failed"
    assert report["checkpoint_id"] == labels["latest"]["checkpoint_id"]
    assert ("before final evaluation" if phase == "after_update" else "before final report") in report["error"]
    expected_error = "tokenizer snapshot SHA-256 mismatch" if source == "tokenizer" else "data fingerprint changed"
    assert expected_error in report["error"]
    journal = [json.loads(line) for log in (directory / "run_records").glob("*/*/events.jsonl")
               for line in log.read_bytes().splitlines()]
    assert any(row["event"] == "finished" and row["status"] == "evaluation_failed"
               and row["error"] == report["error"] for row in journal)
    assert find_last_step(directory, purpose="resume") == 2
    before = load_checkpoint_with_tokenizer(directory, 2, "cpu", load_optimizer=True)
    updates = trajectory._updates(root)
    assert [row[0] for row in updates] == [1, 2]

    if source == "val":
        path.write_bytes(initial)
        resume = [arg for arg in args if not arg.startswith(("--model-step=", "--init-model-tag=", "--init-checkpoint-id="))]
        retried = trajectory._run([*resume, "--resume-step=2"], root)
        assert retried.returncode == 0, retried.stdout + retried.stderr
        assert trajectory._updates(root) == updates
        assert json.loads((directory / "labels.json").read_bytes())["final"] == labels["latest"]
        after = load_checkpoint_with_tokenizer(directory, 2, "cpu", load_optimizer=True)
        trajectory._assert_identical(before[:3], after[:3])

        final_report = directory / "sft_eval_000002.json"
        final_bytes = final_report.read_bytes()
        with monkeypatch.context() as scenario:
            scenario.setattr(trajectory, "_RUN_SFT", _MUTATE_INPUT + trajectory._RUN_SFT)
            scenario.setenv("SFT_MUTATION_PATH", str(path))
            scenario.setenv("SFT_MUTATION_PHASE", "after_admission")
            rejected = trajectory._run([*resume, "--resume-step=2"], root)
        assert rejected.returncode == 1, rejected.stdout + rejected.stderr
        assert "data fingerprint changed" in rejected.stderr
        assert any(b"before reusing final evaluation" in log.read_bytes()
                   for log in (directory / "run_records").glob("*/*/events.jsonl"))
        assert final_report.read_bytes() == final_bytes
        assert json.loads((directory / "labels.json").read_bytes())["final"] == labels["latest"]
        assert trajectory._updates(root) == updates
