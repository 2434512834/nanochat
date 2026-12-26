"""Opt-in offline CUDA exercise with explicit real data and pinned tokenizer."""
import json
import os
from pathlib import Path
import shutil

import pytest
import torch

import test_base_four_step_resume as trajectory
import test_base_signal_resume as base


@pytest.mark.skipif(not os.environ.get("NANOCHAT_WARMUP_DATA"), reason="offline GPU data opt-in")
def test_real_context_resume(tmp_path, monkeypatch):
    assert torch.cuda.is_available()
    root = Path(os.environ["NANOCHAT_WARMUP_DATA"])
    tok = Path(os.environ["NANOCHAT_WARMUP_TOKENIZER"])
    assert os.environ["NANOCHAT_TOKENIZER_SHA256"]
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    # The direct BASE launcher must work without an outer supervisor.
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(base, "_RUN_BASE", base._RUN_BASE.replace(
        "import torch\n", "import torch\n" + trajectory._OBSERVE, 1))
    for key in ("EXIT_AT_TWO", "NANOCHAT_TEST_BPB"):
        monkeypatch.delenv(key, raising=False)
    full, part = tmp_path/"full", tmp_path/"part"
    for folder in (full, part):
        shutil.copytree(tok, folder/"tokenizer")
    backend = os.environ.get("NANOCHAT_WARMUP_BACKEND", "sdpa")
    assert backend in ("sdpa", "fa2")
    args = ["--device-type=cuda", "--cuda-graph=off", f"--attention-backend={backend}", "--compute-dtype=bfloat16",
            "--depth=2", "--aspect-ratio=64", "--head-dim=64", "--attention=mha", "--ffn-activation=swiglu",
            "--window-pattern=L", "--max-seq-len=12288", "--device-batch-size=1", "--independent-documents",
            "--length-warmup=steps:0=2048,1=4096,2=8192,3=12288", "--total-batch-size=24576",
            "--num-iterations=4", "--packing-buffer-size=32", "--eval-every=2", "--eval-tokens=12288",
            "--core-metric-every=-1", "--sample-every=-1", "--save-every=1", "--model-tag=trajectory",
            f"--dataset-path={root}", "--model-seed=123", "--data-shuffle-seed=321",
            "--warmup-steps=2", "--warmdown-ratio=.5", "--weight-decay=0", "--gap-every=1"]

    if backend == "fa2":
        args.append("--fa2-deterministic")

    def run(folder, extra=()):
        process = base._run_training([*args, *extra], base_dir=folder, send_signal=False, offline=True)
        assert process.returncode == 0, process.stdout[-1400:]+process.stderr[-2200:]

    run(full)
    with monkeypatch.context() as env:
        env.setenv("EXIT_AT_TWO", "1")
        run(part)
    run(part, ["--resume-from-step=2"])
    for step in range(1, 5):
        a, b = [json.loads((path/f"observed-{step}.json").read_text()) for path in (full, part)]
        print(step, a["valid_targets"], a["loss_nats_sum"]/a["valid_targets"], a["learning_rates"])
        assert len(a["consumed"]) == (4 if step == 3 else 2)
        trajectory._exact(a, b)
        trajectory._exact(*[torch.load(folder/f"observed-{step}.pt", weights_only=True) for folder in (full, part)])
        left, right = [trajectory.checkpoints.load_checkpoint_with_tokenizer(
            folder/"base_checkpoints/trajectory", step, torch.device("cpu"), load_optimizer=True)
            for folder in (full, part)]
        trajectory._exact(left[:2], right[:2])
        for name in ("dataloader", "training_schedule", "val_bpb"):
            trajectory._exact(left[2][name], right[2][name])
        for name in ("torch_rng_states", "length_state", "gap_history", "smooth_train_loss"):
            trajectory._exact(left[2]["loop_state"][name], right[2]["loop_state"][name])
        state = left[2]["loop_state"]["length_state"]
        assert sum(state["input_tokens"].values()) == 24576*step
        print(state, left[2]["val_bpb"])
