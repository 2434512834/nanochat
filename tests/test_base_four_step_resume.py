"""Four committed BASE updates against a process restart at step two."""
import hashlib
import json
import struct

import pytest
import torch

import test_base_signal_resume as base
from nanochat import checkpoint_manager as checkpoints


# Observe the inputs consumed by the model itself, before reusable buffers change.
# Draw once per successful update so a missing process-global RNG is observable.
_OBSERVE = r"""
import json, random
import numpy as np
from pathlib import Path
from nanochat.gpt import GPT
import nanochat.run_identity as identity
identity._git_revision = lambda _: None
random.seed(17)
np.random.seed(19)
original_forward = GPT.forward
consumed = []
def trace_inputs(self, *args, **kwargs):
    if self.training and torch.is_grad_enabled() and len(args) >= 2:
        consumed.append([args[0].tolist(), args[1].tolist(), kwargs["document_ids"].tolist()])
    return original_forward(self, *args, **kwargs)
GPT.forward = trace_inputs
from nanochat.optim import MuonAdamW
original_step = MuonAdamW.step
def trace_gradients(self, *args, **kwargs):
    # Capture before the optimizer can clip AdamW gradients in place.
    gradients = [[p.grad.detach().cpu().clone() if p.grad is not None else None
                  for p in group["params"]] for group in self.param_groups]
    result = original_step(self, *args, **kwargs)
    pending.append(gradients)
    return result
pending = []
MuonAdamW.step = trace_gradients
original_log = identity.RunRecorder.log
def traced_log(self, event, *, step=None, **fields):
    original_log(self, event, step=step, **fields)
    if event == "update":
        row = {k:fields[k] for k in ("loss_nats_sum", "valid_targets", "lr_multiplier", "learning_rates")}
        row.update(step=step, consumed=consumed,
                   rng=[random.random(), np.random.random(), torch.rand(()).item()])
        path = Path(os.environ["NANOCHAT_BASE_DIR"])/f"observed-{step}.json"
        assert len(pending) == 1
        torch.save(pending.pop(), path.with_suffix(".pt"))
        with path.open("x") as f:
            json.dump(row, f, allow_nan=False)
        consumed.clear()
        if step == 2 and os.environ.get("EXIT_AT_TWO"):
            os.kill(os.getpid(), signal.SIGTERM)
identity.RunRecorder.log = traced_log
"""


def _exact(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                           b.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _exact(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _exact(x, y)
    elif isinstance(a, float):
        assert struct.pack("!d", a) == struct.pack("!d", b)
    else:
        assert a == b


def _prepare(tmp_path, monkeypatch, hook):
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "EXIT_AT_TWO", "NANOCHAT_TEST_BPB",
                 "NANOCHAT_TEST_BASE_FAULT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(base, "_RUN_BASE", base._RUN_BASE.replace(
        "import torch\n", "import torch\n" + hook, 1))
    data = tmp_path / "dataset"
    for split, offset in (("train", 0), ("val", 100)):
        base._write_shard(data / split / "sample.parquet", offset=offset)
    full, part = tmp_path / "full", tmp_path / "part"
    for root in (full, part):
        base._make_tokenizer(root / "tokenizer")
    args = [
        "--device-type=cpu", "--attention-backend=sdpa", "--depth=1",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
        "--window-pattern=L", "--max-seq-len=8", "--ffn-align=64",
        "--embedding-precision=C", "--device-batch-size=1", "--independent-documents",
        "--max-grad-norm=.1", "--total-batch-size=16", "--num-iterations=4",
        "--packing-buffer-size=4", "--eval-every=2", "--eval-tokens=16",
        "--core-metric-every=-1", "--sample-every=-1", "--save-every=1",
        "--model-tag=trajectory", f"--dataset-path={data}", "--track-packed-refs",
        "--model-seed=123", "--data-shuffle-seed=321", "--warmup-steps=2",
        "--warmdown-ratio=.5", "--weight-decay=0", "--attention-dropout=.2",
    ]
    return full, part, args


@pytest.mark.parametrize("dsa,warmup", [(False, False), (True, False), (False, True)])
def test_base_four_updates_match_two_plus_two(tmp_path, monkeypatch, dsa, warmup):
    full, part, args = _prepare(tmp_path, monkeypatch, _OBSERVE)
    if warmup:
        args.extend(["--length-warmup=steps:0=4,2=8", "--gap-every=1"])
    if dsa:
        args.remove("--attention=mha")
        args.remove("--attention-dropout=.2")
        args.extend(["--attention=dsa", "--dsa-top-k=128", "--dsa-score-gap=4"])

    def run(root, extra=()):
        result = base._run_training([*args, *extra], base_dir=root, send_signal=False)
        assert result.returncode == 0, result.stdout[-1200:] + result.stderr[-1800:]

    def directory(root):
        return root / "base_checkpoints" / "trajectory"

    run(full)
    with monkeypatch.context() as env:
        env.setenv("EXIT_AT_TWO", "1")
        run(part)
    assert checkpoints.find_last_step(directory(part), purpose="resume") == 2
    boundary = json.loads((directory(part) / "meta_000002.json").read_bytes())
    assert boundary["optimization_run"]["status"] == "signal_stopped"
    if dsa:
        assert boundary["model_config"]["dsa_backward"] == "visible"
    run(part, ["--resume-from-step=2"])

    for step in range(1, 5):
        a, b = [json.loads((root / f"observed-{step}.json").read_bytes()) for root in (full, part)]
        assert a["step"] == step and len(a["consumed"]) == 2 and a["valid_targets"] > 0
        if warmup:
            assert len(a["consumed"][0][0][0]) == (4 if step <= 2 else 8)
        print("trajectory", step, a["loss_nats_sum"] / a["valid_targets"], a["valid_targets"],
              a["lr_multiplier"], a["learning_rates"], a["rng"], b["rng"])
        _exact(a, b)
        gradients = [torch.load(root / f"observed-{step}.pt", weights_only=True) for root in (full, part)]
        assert any(g is not None and g.count_nonzero() for group in gradients[0] for g in group)
        _exact(*gradients)
        left, right = [checkpoints.load_checkpoint_with_tokenizer(
            directory(root), step, torch.device("cpu"), load_optimizer=True) for root in (full, part)]
        _exact(left[:2], right[:2])
        for record in (left[2], right[2]):
            rng = record["loop_state"]
            if warmup:
                assert sum(rng["length_state"]["input_tokens"].values()) == 16*step
                assert len(rng["gap_history"]["loss"]["recent"]) == step
                _exact(left[2]["loop_state"]["gap_history"], right[2]["loop_state"]["gap_history"])
            assert rng["rng_version"] == 2
            assert rng["torch_rng_states"][0]["rank"] == 0
            assert rng["torch_rng_states"][0]["cuda"] is None
            assert set(rng["torch_rng_states"][0]) >= {"cpu", "python", "numpy"}
            # These identify the launch attempt, not the training configuration.
            report = record["training_policy"]["attention_preflight"]
            assert report.pop("file") and report.pop("timestamp")
        for key in ("step", "training_schedule", "amp_scaler", "dataloader", "precision_policy",
                    "model_config", "training_policy", "optimizer_lr_policy",
                    "optimizer_group_initial_lrs", "validation_data_fingerprint", "tokenizer"):
            _exact(left[2][key], right[2][key])
        for key in ("smooth_train_loss", "total_overflows", "cumulative_data_metrics",
                    "source_supervised_tokens", "domain_supervised_tokens", "torch_rng_states"):
            _exact(left[2]["loop_state"][key], right[2]["loop_state"][key])
        _exact(checkpoints.tokenizer_sha256(left[3]), checkpoints.tokenizer_sha256(right[3]))
    print("checkpoint", len(left[0]), len(left[1]["state"]), left[2]["val_bpb"],
          left[2]["loop_state"]["cumulative_data_metrics"])
    assert left[2]["optimization_run"]["final_evaluation_complete"]
    assert right[2]["optimization_run"]["final_evaluation_complete"]
    _exact(left[2]["val_bpb"], right[2]["val_bpb"])
    initial = left[2]["validation_details"]["initial_validation"]
    _exact(initial, right[2]["validation_details"]["initial_validation"])
    assert initial["fingerprint"] == left[2]["validation_data_fingerprint"]
    assert initial["scored_bytes"] == left[2]["validation_details"]["scored_bytes"] > 0
    assert initial["bpb"] > 0


_FAULT = r"""
from nanochat import checkpoint_manager
from nanochat.gpt import GPT
import nanochat.run_identity as identity
identity._git_revision = lambda _: None
mode = os.environ["NANOCHAT_TEST_BASE_FAULT"]
publish = checkpoint_manager.publish_checkpoint_labels
def stop_after_publication(directory, step, *args, **kwargs):
    result = publish(directory, step, *args, **kwargs)
    if mode == "stop" and step == 2:
        os._exit(75)
    return result
checkpoint_manager.publish_checkpoint_labels = stop_after_publication
original = GPT.forward
def inject(self, *args, **kwargs):
    training = self.training and torch.is_grad_enabled() and len(args) >= 2
    if training and mode == "cuda":
        raise torch.cuda.OutOfMemoryError("simulated CUDA OOM")
    if training and mode == "gradient":
        self.lm_head.weight.register_hook(lambda g: g * float("inf"))
    loss = original(self, *args, **kwargs)
    return loss + float("nan") if training and mode == "loss" else loss
GPT.forward = inject
"""


def test_base_failed_resume_preserves_committed_steps(tmp_path, monkeypatch):
    _, root, args = _prepare(tmp_path, monkeypatch, _FAULT)
    directory = root / "base_checkpoints" / "trajectory"
    monkeypatch.setenv("NANOCHAT_TEST_BASE_FAULT", "stop")
    start = base._run_training(args, base_dir=root, send_signal=False)
    assert start.returncode == 75, start.stderr
    assert checkpoints.find_last_step(directory, purpose="resume") == 2

    def recorded():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for pattern in ("meta_*.json", "optim_*.pt", "model_*.pt", "labels.json")
                for p in directory.glob(pattern)}

    baseline = recorded()
    faults = {
        "loss": "Nonfinite global loss",
        "gradient": "NonFiniteGradientError",
        "cuda": "simulated CUDA OOM",
        "conflict": "--warmup-steps conflicts",
        "data": "dataloader initialization failed",
        "optimizer": "does not match the checkpoint manifest",
    }
    for fault, message in faults.items():
        options = [*args, "--resume-from-step=2"]
        if fault == "conflict":
            options[options.index("--warmup-steps=2")] = "--warmup-steps=3"
        monkeypatch.setenv("NANOCHAT_TEST_BASE_FAULT", fault)
        path = {"data": tmp_path / "dataset/train/sample.parquet",
                "optimizer": directory / "optim_000002_rank0.pt"}.get(fault)
        if path is not None:
            data = path.read_bytes()
            path.write_bytes(b"fault-injected")
        try:
            result = base._run_training(options, base_dir=root, send_signal=False)
            assert result.returncode != 0 and message in result.stderr, (fault, result.stderr)
        finally:
            if path is not None:
                path.write_bytes(data)
        assert recorded() == baseline
        assert not any(event["event"] == "update" and event["step"] > 2
                       for file in directory.rglob("events.jsonl") for event in base._events(file.parent))
