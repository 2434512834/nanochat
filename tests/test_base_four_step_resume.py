"""Four committed BASE updates against a process restart at step two."""
import hashlib
from importlib.util import find_spec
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
        assert "reset_document_positions" not in kwargs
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
        "--embedding-precision=C", "--device-batch-size=1",
        "--max-grad-norm=.1", "--total-batch-size=16", "--num-iterations=4",
        "--packing-buffer-size=4", "--eval-every=2", "--eval-tokens=16",
        "--core-metric-every=-1", "--sample-every=-1", "--save-every=1",
        "--model-tag=trajectory", f"--dataset-path={data}", "--track-packed-refs",
        "--model-seed=123", "--data-shuffle-seed=321", "--warmup-steps=2",
        "--warmdown-ratio=.5", "--weight-decay=0", "--attention-dropout=.2",
    ]
    return full, part, args


_ACCUMULATION_BOUNDARY = r"""
import os
from nanochat.gpt import GPT
from nanochat.optim import MuonAdamW

scenario = os.environ["NANOCHAT_TEST_BASE_FAULT"]
original = GPT.forward

def inject(self, inputs, targets=None, **options):
    training = self.training and torch.is_grad_enabled() and targets is not None
    if training and scenario == "zero":
        targets.fill_(-1)
    value = original(self, inputs, targets, **options)
    if training and scenario == "large":
        value = value + value.new_tensor(3e38)
        assert torch.isfinite(value)
    return value

GPT.forward = inject
if scenario == "zero":
    def unexpected_update(*args, **kwargs):
        raise AssertionError("optimizer invoked with zero supervised targets")

    MuonAdamW.step = unexpected_update
"""


@pytest.mark.parametrize("scenario", ["large", "zero"])
def test_base_real_accumulation_checks_finite_sum_and_global_supervision(tmp_path, monkeypatch, scenario):
    root, _, args = _prepare(tmp_path, monkeypatch, _ACCUMULATION_BOUNDARY)
    args[args.index("--num-iterations=4")] = "--num-iterations=1"
    args[args.index("--warmup-steps=2")] = "--warmup-steps=0"
    args[args.index("--eval-every=2")] = "--eval-every=-1"
    monkeypatch.setenv("NANOCHAT_TEST_BASE_FAULT", scenario)
    result = base._run_training(args, base_dir=root, send_signal=False)
    directory = root / "base_checkpoints" / "trajectory"
    updates = [event for file in directory.rglob("events.jsonl")
               for event in base._events(file.parent) if event["event"] == "update"]

    if scenario == "zero":
        assert result.returncode != 0 and "zero valid targets across all ranks" in result.stderr, result.stderr
        assert not updates and not list(directory.glob("meta_*.json"))
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        update, = updates
        expected = 2 * torch.tensor(3e38).item()
        assert update["loss_nats_sum"] == pytest.approx(expected, rel=1e-12)
        assert update["valid_targets"] > 0
        assert update["loss_per_target"] == pytest.approx(expected / update["valid_targets"])
        assert checkpoints.find_last_step(directory, purpose="resume") == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_base_cuda_prefetch_step_timing_does_not_synchronize_whole_device(tmp_path, monkeypatch):
    from nanochat.prefetch import SUPPORTED

    if not SUPPORTED:
        pytest.skip("requires the Linux CPU prefetch ring")
    hook = r"""
from nanochat.gpt import GPT
from nanochat.run_identity import RunRecorder

in_training_window = False
forward, synchronize, record = GPT.forward, torch.cuda.synchronize, RunRecorder.log

def track_forward(self, inputs, targets=None, **options):
    global in_training_window
    if self.training and torch.is_grad_enabled() and targets is not None:
        in_training_window = True
    return forward(self, inputs, targets, **options)

def check_sync(*args, **kwargs):
    if in_training_window and sys._getframe(1).f_code.co_filename.endswith("/scripts/base_train.py"):
        raise AssertionError("device-wide synchronization during a prefetched BASE training window")
    return synchronize(*args, **kwargs)

def finish(self, event, **data):
    global in_training_window
    if event == "update":
        assert in_training_window
        in_training_window = False
    return record(self, event, **data)

GPT.forward, torch.cuda.synchronize, RunRecorder.log = track_forward, check_sync, finish
"""
    root, _, args = _prepare(tmp_path, monkeypatch, hook)
    args[args.index("--device-type=cpu")] = "--device-type=cuda"
    args[args.index("--num-iterations=4")] = "--num-iterations=2"
    args[args.index("--warmup-steps=2")] = "--warmup-steps=0"
    args[args.index("--eval-every=2")] = "--eval-every=-1"
    args[args.index("--save-every=1")] = "--save-every=-1"
    args.extend(("--compute-dtype=float32", "--cuda-graph=off", "--prefetch"))
    monkeypatch.setenv("NANOCHAT_MEASURE_CUDA", "1")
    result = base._run_training(args, base_dir=root, send_signal=False, profile=False)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "CPU prefetch: RAM limit" in result.stdout
    directory = root / "base_checkpoints" / "trajectory"
    updates = [event for file in directory.rglob("events.jsonl")
               for event in base._events(file.parent) if event["event"] == "update"]
    assert [event["step"] for event in updates] == [1, 2]
    assert all(event["cuda_ms"] > 0 and event["valid_targets"] > 0 for event in updates)


@pytest.mark.parametrize("dsa,warmup", [(False, False), (True, False), (False, True)])
def test_base_four_updates_match_two_plus_two(tmp_path, monkeypatch, dsa, warmup):
    _assert_base_four_updates(tmp_path, monkeypatch, dsa=dsa, warmup=warmup)


def test_base_fim_four_updates_match_two_plus_two(tmp_path, monkeypatch):
    _assert_base_four_updates(tmp_path, monkeypatch, fim=True)


def test_strict_base_replays_with_eager_model(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    _assert_base_four_updates(tmp_path, monkeypatch, strict=True)


def test_strict_base_replays_pure_kda(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    _assert_base_four_updates(tmp_path, monkeypatch, strict=True, kda=True)


@pytest.mark.skipif(not torch.cuda.is_available() or find_spec("fla") is None,
                    reason="requires CUDA and the locked FLA package")
@pytest.mark.parametrize("length,depth,variant,graph", [
    (128, 1, "kda", False),
    (512, 1, "kda", False),
    (4096, 2, "kda", False),
    (12288, 2, "kda", False),
    (4096, 4, "kda+mha", False),
    (512, 1, "kda", True),
    (4096, 2, "kda", True),
    (12288, 2, "kda", True),
    (4096, 4, "kda+mha", True),
])
def test_strict_base_replays_cuda_bf16_fla(tmp_path, monkeypatch, length, depth, variant, graph):
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    if length > 128:
        def write_shard(path, *, offset):
            path.parent.mkdir(parents=True)
            # Differently sized local documents keep packing and cursor recovery active.
            texts = [f"e{offset + i} " * (length // 8 + i * 23) for i in range(16)]
            base.pq.write_table(base.pa.table({"text": texts}), path, row_group_size=4)
        monkeypatch.setattr(base, "_write_shard", write_shard)
    _assert_base_four_updates(tmp_path, monkeypatch, strict=True, kda=True,
                              cuda_fla=(length, depth, variant, graph))


def test_strict_base_replays_dynamic_indexcache(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_STRICT_REPLAY", "1")
    _assert_base_four_updates(tmp_path, monkeypatch, indexcache=True, strict=True)


def _assert_base_four_updates(tmp_path, monkeypatch, *, dsa=False, warmup=False, fim=False,
                              strict=False, indexcache=False, kda=False, cuda_fla=False):
    hook = _OBSERVE
    if cuda_fla:
        length, depth, variant, graph = cuda_fla
        hook = hook.replace("    return original_forward(self, *args, **kwargs)", """
    result = original_forward(self, *args, **kwargs)
    if self.training and torch.is_grad_enabled() and len(args) >= 2:
        from nanochat.attention.gdn import GatedDeltaNet
        assert self.compute_dtype == torch.bfloat16
        paths = [block.attn.last_gdn_backend for block in self.transformer.h
                 if isinstance(block.attn, GatedDeltaNet)]
        assert paths and set(paths) == {"fla"}
    return result""")
        if graph:
            # Observe the logical graph input outside capture. The static
            # copies inside capture cannot be read back synchronously.
            hook = hook.replace(
                '        consumed.append([args[0].tolist(), args[1].tolist(), kwargs["document_ids"].tolist()])',
                '        assert kwargs.get("document_ids") is None',
            ) + """
from nanochat.gpu_profiles.graph import GraphedTrainStep
original_graph_call = GraphedTrainStep.__call__
def trace_graph(self, x, y, divisor, documents=None):
    assert documents is None
    consumed.append([x.tolist(), y.tolist(), None])
    return original_graph_call(self, x, y, divisor, documents)
GraphedTrainStep.__call__ = trace_graph
"""
    full, part, args = _prepare(tmp_path, monkeypatch, hook)
    if cuda_fla:
        monkeypatch.setattr(base, "_RUN_BASE", base._RUN_BASE.replace("torch.compile = no_compile\n", ""))
    if kda:
        args[args.index("--attention=mha")] = "--attention=kda"
        args.remove("--attention-dropout=.2")
    if cuda_fla:
        for old, new in (
            ("--device-type=cpu", "--device-type=cuda"), ("--max-seq-len=8", f"--max-seq-len={length}"),
            ("--total-batch-size=16", f"--total-batch-size={2 * length}"),
            ("--eval-tokens=16", f"--eval-tokens={2 * length}"),
            ("--depth=1", f"--depth={depth}"), ("--aspect-ratio=64", f"--aspect-ratio={64 // depth}"),
            ("--attention=kda", f"--attention={variant}"),
        ):
            args[args.index(old)] = new
        args.extend(("--compute-dtype=bfloat16", "--full-sequence-backend=fla",
                     f"--cuda-graph={'on' if graph else 'off'}",
                     "--no-prefetch", "--fused-ce=off"))
        if graph:
            args.append("--no-independent-documents")
    if warmup:
        args.extend(["--length-warmup=steps:0=4,2=8", "--gap-every=1"])
    if dsa:
        args.remove("--attention=mha")
        args.remove("--attention-dropout=.2")
        args.extend(["--attention=dsa", "--dsa-top-k=128", "--dsa-score-gap=4"])
    if indexcache:
        args.remove("--attention-dropout=.2")
        for old, new in (
            ("--depth=1", "--depth=2"),
            ("--max-seq-len=8", "--max-seq-len=129"),
            ("--total-batch-size=16", "--total-batch-size=258"),
            ("--eval-tokens=16", "--eval-tokens=129"),
            ("--attention=mha", "--attention=gated-dsa+indexcache"),
        ):
            args[args.index(old)] = new
        args.extend(("--sparse-budget=64", "--index-refresh-threshold=.98", "--full-sequence-backend=torch"))
    if fim:
        from nanochat.training_routes.fim import MARKERS

        args[args.index("--max-seq-len=8")] = "--max-seq-len=64"
        args[args.index("--total-batch-size=16")] = "--total-batch-size=128"
        args[args.index("--eval-tokens=16")] = "--eval-tokens=128"
        args.extend(("--fim-rate=1", "--fim-spm-rate=0.5", "--shuffle-buffer-size=5"))

    def run(root, extra=()):
        result = base._run_training([*args, *extra], base_dir=root, send_signal=False)
        assert result.returncode == 0, result.stdout[-1200:] + result.stderr[-1800:]
        if strict:
            assert "Strict replay: eager model execution" in result.stdout
        if cuda_fla and graph:
            assert "CUDA Graph: first forward/backward replay completed" in result.stdout

    def directory(root):
        return root / "base_checkpoints" / "trajectory"

    run(full)
    with monkeypatch.context() as env:
        env.setenv("EXIT_AT_TWO", "1")
        run(part)
    assert checkpoints.find_last_step(directory(part), purpose="resume") == 2
    boundary = json.loads((directory(part) / "meta_000002.json").read_bytes())
    assert boundary["optimization_run"]["status"] == "signal_stopped"
    if strict:
        assert boundary["training_schedule"]["strict_eager_model"] is True
    if dsa:
        assert boundary["model_config"]["dsa_backward"] == "visible"
    if kda:
        assert boundary["model_config"]["attention_variant"] == (variant if cuda_fla else "kda")
    if indexcache:
        assert boundary["model_config"]["index_refresh_threshold"] == .98
    if fim:
        config = boundary["dataloader"]["states"][0]["config"]
        assert config["fim_rate"] == 1.0 and config["fim_spm_rate"] == 0.5
    run(part, ["--resume-from-step=2"])

    saw_resumed_fim = False
    for step in range(1, 5):
        a, b = [json.loads((root / f"observed-{step}.json").read_bytes()) for root in (full, part)]
        assert a["step"] == step and len(a["consumed"]) == 2 and a["valid_targets"] > 0
        if warmup:
            assert len(a["consumed"][0][0][0]) == (4 if step <= 2 else 8)
        print("trajectory", step, a["loss_nats_sum"] / a["valid_targets"], a["valid_targets"],
              a["lr_multiplier"], a["learning_rates"], a["rng"], b["rng"])
        if step == 4:
            assert a["lr_multiplier"] == pytest.approx(.05)
        _exact(a, b)
        gradients = [torch.load(root / f"observed-{step}.pt", weights_only=True) for root in (full, part)]
        assert any(g is not None and g.count_nonzero() for group in gradients[0] for g in group)
        _exact(*gradients)
        left, right = [checkpoints.load_checkpoint_with_tokenizer(
            directory(root), step, torch.device("cpu"), load_optimizer=True) for root in (full, part)]
        if fim and step > 2:
            saw_resumed_fim |= any(MARKERS[2] in left[3].decode(row)
                                   for inputs, _, _ in b["consumed"] for row in inputs)
        _exact(left[:2], right[:2])
        for record in (left[2], right[2]):
            rng = record["loop_state"]
            if warmup:
                assert sum(rng["length_state"]["input_tokens"].values()) == 16*step
                assert len(rng["gap_history"]["loss"]["recent"]) == step
                _exact(left[2]["loop_state"]["gap_history"], right[2]["loop_state"]["gap_history"])
            assert rng["rng_version"] == 2
            assert rng["torch_rng_states"][0]["rank"] == 0
            assert (rng["torch_rng_states"][0]["cuda"] is not None) == bool(cuda_fla)
            assert set(rng["torch_rng_states"][0]) >= {"cpu", "python", "numpy"}
            # These identify the launch attempt, not the training configuration.
            report = record["training_policy"]["attention_preflight"]
            assert report.pop("file") and report.pop("timestamp")
        for key in ("step", "training_schedule", "dataloader", "precision_policy",
                    "model_config", "training_policy", "optimizer_lr_policy",
                    "optimizer_group_initial_lrs", "validation_data_fingerprint", "tokenizer"):
            _exact(left[2][key], right[2][key])
        for key in ("smooth_train_loss", "cumulative_data_metrics",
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
    if fim:
        assert saw_resumed_fim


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
        "schedule": "inconsistent BASE training schedule: final_lr_frac",
        "legacy-muon": "Unsupported BASE Muon momentum schedule",
        "legacy-segmented": "Segmented BASE checkpoints cannot resume",
        "data": "BASE data isolation failed: ArrowInvalid",
        "optimizer": "does not match the checkpoint manifest",
    }
    for fault, message in faults.items():
        options = [*args, "--resume-from-step=2"]
        if fault == "conflict":
            options[options.index("--warmup-steps=2")] = "--warmup-steps=3"
        monkeypatch.setenv("NANOCHAT_TEST_BASE_FAULT", fault)
        path = {"data": tmp_path / "dataset/train/sample.parquet",
                "schedule": directory / "meta_000002.json",
                "legacy-muon": directory / "meta_000002.json",
                "legacy-segmented": directory / "meta_000002.json",
                "optimizer": directory / "optim_000002_rank0.pt"}.get(fault)
        if path is not None:
            data = path.read_bytes()
        try:
            if fault == "schedule":
                meta = json.loads(data)
                assert meta["training_schedule"]["final_lr_frac"] == meta["user_config"]["final_lr_frac"] == .05
                meta["user_config"]["final_lr_frac"] = .95
                path.write_text(json.dumps(meta))
                assert checkpoints.find_last_step(directory, purpose="resume") == 1
                assert checkpoints.find_last_step(directory, purpose="model") == 2
            elif fault == "legacy-muon":
                meta = json.loads(data)
                meta["training_schedule"]["muon_momentum_schedule"] = "fixed_400"
                path.write_text(json.dumps(meta))
            elif fault == "legacy-segmented":
                meta = json.loads(data)
                meta["training_policy"].update(independent_documents=True, reset_document_positions=True)
                meta["dataloader"]["states"][0]["config"]["independent_documents"] = True
                path.write_text(json.dumps(meta))
            elif path is not None:
                path.write_bytes(b"fault-injected")
            result = base._run_training(options, base_dir=root, send_signal=False)
            assert result.returncode != 0 and message in result.stderr, (fault, result.stderr)
        finally:
            if path is not None:
                path.write_bytes(data)
        assert recorded() == baseline
        assert not any(event["event"] == "update" and event["step"] > 2
                       for file in directory.rglob("events.jsonl") for event in base._events(file.parent))
