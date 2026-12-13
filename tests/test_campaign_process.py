"""Opt-in real CLI smoke: fresh, interruption, resume, evaluation retry."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tiktoken

from nanochat.campaign import Campaign
from nanochat.checkpoint_manager import tokenizer_sha256
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN
from data.verifiable_tasks import write_dataset


RUN = r"""
import os
import runpy
import signal
import sys
import torch

torch.compile = lambda model=None, **kwargs: (lambda fn: fn) if model is None else model
module = sys.argv.pop(1)
if os.environ.get('SMOKE_STOP_BASE') == '1':
    from nanochat.run_identity import RunRecorder
    original_log = RunRecorder.log
    sent = False
    def signal_after_update(self, event, *, step=None, **fields):
        global sent
        original_log(self, event, step=step, **fields)
        if not sent and event == 'update' and step == 1:
            sent = True
            os.kill(os.getpid(), signal.SIGTERM)
    RunRecorder.log = signal_after_update
if os.environ.get('SMOKE_STOP_SFT') == '1':
    import nanochat.checkpoint_manager as manager
    original_save = manager.save_checkpoint
    def crash_after_checkpoint(directory, step, *args, **kwargs):
        original_save(directory, step, *args, **kwargs)
        if 'chatsft_checkpoints' in str(directory) and step == 1:
            os._exit(75)
    manager.save_checkpoint = crash_after_checkpoint
sys.argv = [module, *sys.argv[1:]]
runpy.run_module(module, run_name='__main__')
"""


def _run(module, args, *, root, run_id, dataset_sha, stop_base=False, stop_sft=False):
    env = os.environ.copy()
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(name, None)
    env.update(NANOCHAT_BASE_DIR=str(root), NANOCHAT_RUN_ID=run_id,
               NANOCHAT_DATASET_SHA256=dataset_sha, NANOCHAT_DTYPE="float32",
               NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", WANDB_MODE="disabled",
               SMOKE_STOP_BASE="1" if stop_base else "0",
               SMOKE_STOP_SFT="1" if stop_sft else "0")
    return subprocess.run([sys.executable, "-c", RUN, module, *args],
                          cwd=Path(__file__).resolve().parents[1], env=env,
                          capture_output=True, text=True, timeout=180)


@pytest.mark.skipif(os.environ.get("NANOCHAT_RUN_CAMPAIGN_SMOKE") != "1",
                    reason="opt-in process smoke; run with NANOCHAT_RUN_CAMPAIGN_SMOKE=1")
def test_campaign_fresh_resume_and_evaluation_retry(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    ranks = {bytes([value]): value for value in range(256)}
    specials = {name: 256 + index for index, name in enumerate(SPECIAL_TOKENS)}
    tokenizer = RustBPETokenizer(tiktoken.Encoding(
        "campaign-smoke", pat_str=SPLIT_PATTERN,
        mergeable_ranks=ranks, special_tokens=specials,
    ), "<|bos|>")
    tokenizer.save(root / "tokenizer")
    dataset = tmp_path / "data"
    for split in ("train", "val", "test"):
        folder = dataset / split
        folder.mkdir(parents=True)
        rows = [{"text": f"{split} example {index}: hello there and many words",
                 "turns": [f"{split} question {index}", f"{split} answer {index}"]}
                for index in range(16)]
        pq.write_table(pa.Table.from_pylist(rows), folder / "tiny.parquet", row_group_size=4)
    digest = hashlib.sha256()
    for path in sorted(dataset.rglob("*.parquet")):
        digest.update(path.relative_to(dataset).as_posix().encode())
        digest.update(path.read_bytes())
    dataset_sha = digest.hexdigest()
    campaign = Campaign(root)
    with campaign.locked():
        campaign.open(mode="fresh", model_tag="smoke", base_steps=2, sft_steps=2,
                      settings_sha256=hashlib.sha256(b"smoke-v1").hexdigest(),
                      dataset_sha256=dataset_sha,
                      tokenizer_sha256=tokenizer_sha256(tokenizer))
        assert campaign.next_action() == ("base_train", None)
    run_id = campaign.manifest["run_id"]
    base_args = ["--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
                 "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
                 "--window-pattern=L", "--max-seq-len=128", "--ffn-align=64",
                 "--embedding-precision=C", "--device-batch-size=1",
                 "--total-batch-size=128", "--num-iterations=2",
                 "--packing-buffer-size=4", "--eval-every=-1", "--eval-tokens=0",
                 "--core-metric-every=-1", "--sample-every=-1", "--save-every=1",
                 "--model-tag=smoke", f"--dataset-path={dataset}"]
    first = _run("scripts.base_train", base_args, root=root, run_id=run_id,
                 dataset_sha=dataset_sha, stop_base=True)
    assert first.returncode == 0, first.stdout + first.stderr
    with campaign.locked():
        assert campaign.next_action() == ("base_train", 1)
    resumed = _run("scripts.base_train", [*base_args, "--resume-from-step=1"],
                   root=root, run_id=run_id, dataset_sha=dataset_sha)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    with campaign.locked():
        assert campaign.next_action() == ("base_eval", 2)
    base_eval = _run("scripts.base_eval", ["--device-type=cpu", "--attention-backend=sdpa",
        "--model-tag=smoke", "--step=2", f"--dataset-path={dataset}",
        "--device-batch-size=1", "--split-tokens=128", "--eval=bpb", "--split=test",
        "--bpb-breakdown"], root=root, run_id=run_id, dataset_sha=dataset_sha)
    assert base_eval.returncode == 0, base_eval.stdout + base_eval.stderr
    with campaign.locked():
        report = campaign.find_base_report(split="test")
        campaign.record_evaluation("base_eval", report)
        assert campaign.next_action() == ("chat_sft", None)
    sft_args = ["--device-type=cpu", "--attention-backend=sdpa", "--model-tag=smoke",
                "--model-step=2", "--sft-dataset-path=" + str(dataset),
                "--max-seq-len=128", "--device-batch-size=1", "--total-batch-size=128",
                "--num-iterations=2", "--eval-every=-1", "--eval-tokens=128",
                "--sft-test-tokens=128", "--chatcore-every=-1", "--save-every=1",
                "--load-optimizer=0", "--min-val-examples=1", "--min-val-targets=1",
                "--min-val-task-examples=1"]
    crashed = _run("scripts.chat_sft", sft_args, root=root, run_id=run_id,
                   dataset_sha=dataset_sha, stop_sft=True)
    assert crashed.returncode == 75, crashed.stdout + crashed.stderr
    with campaign.locked():
        assert campaign.next_action() == ("chat_sft", 1)
    resumed_sft = _run("scripts.chat_sft", [arg for arg in sft_args if not arg.startswith("--model-step=")]
                       + ["--resume-step=1"], root=root, run_id=run_id, dataset_sha=dataset_sha)
    assert resumed_sft.returncode == 0, resumed_sft.stdout + resumed_sft.stderr
    with campaign.locked():
        assert campaign.next_action() == ("sft_eval", 2)
    suite = root / "one_case.jsonl"
    suite.write_text(json.dumps({
        "id": "hello", "domain": "smoke", "slice": "fixed", "metric": "exact",
        "scoring_rule": "literal_v2", "messages": [{"role": "user", "content": "Say hello"}],
        "answer": "hello",
    }) + "\n", encoding="utf-8")
    report = root / "one_case_report.json"
    fixed = _run("scripts.fixed_eval", ["--device-type=cpu", "--attention-backend=sdpa",
        "--source=sft", "--model-tag=smoke", "--step=2", f"--suite={suite}",
        "--suite-sha256=" + hashlib.sha256(suite.read_bytes()).hexdigest(),
        "--max-new-tokens=4", f"--output={report}"], root=root,
        run_id=run_id, dataset_sha=dataset_sha)
    assert fixed.returncode == 0, fixed.stdout + fixed.stderr
    with campaign.locked():
        campaign.record_evaluation("sft_eval", report)
        assert campaign.next_action() == ("accept", None)
        accepted = campaign.accept()
        assert accepted["experiment_completed"]
        assert accepted["resumable"], accepted["restore_errors"]
        assert accepted["inferable"], accepted["inference_errors"]
        assert campaign.next_action() == ("done", None)

    # A separate SFT phase consumes the same verified Base weights through the
    # generated JSONL adapter; all three task templates fit this 128-token model.
    generated = tmp_path / "generated"
    write_dataset(generated, train_per_task=2, dev_per_task=1, test_per_task=1)
    shutil.copytree(root / "base_checkpoints" / "smoke",
                    root / "base_checkpoints" / "synthetic")
    synthetic = _run("scripts.chat_sft", [
        "--device-type=cpu", "--attention-backend=sdpa", "--model-tag=synthetic",
        "--model-step=2", f"--verifiable-task-dir={generated}",
        "--max-seq-len=128", "--device-batch-size=1", "--total-batch-size=128",
        "--num-iterations=1", "--eval-every=-1", "--eval-tokens=128",
        "--sft-test-tokens=128", "--chatcore-every=-1", "--save-every=1",
        "--load-optimizer=0", "--min-val-examples=1", "--min-val-targets=1",
        "--min-val-task-examples=1",
    ], root=root, run_id=run_id, dataset_sha=dataset_sha)
    assert synthetic.returncode == 0, synthetic.stdout + synthetic.stderr
    synthetic_meta = json.loads((root / "chatsft_checkpoints" / "synthetic" /
                                 "meta_000001.json").read_text(encoding="utf-8"))
    assert synthetic_meta["sft_resume"]["config"]["verifiable_task_dir"] == str(generated)
    assert synthetic_meta["sft_task_supervised_tokens"]
