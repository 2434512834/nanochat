"""Opt-in tiny A800 reproducer. Retain the exact CPU fixture and CUDA RNG checks."""
import json
import os

import pytest
import torch

import test_base_four_step_resume as trajectory
import test_base_signal_resume as base
from experiments.facts_evidence import resume


_TRACE = r"""
import hashlib
import nanochat.optim as audit_optim

def trace_optimizer_stage(name):
    original = getattr(audit_optim, name)
    def digest(t):
        return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    def traced(*args):
        inputs = [digest(t.reshape(-1)) for t in args if torch.is_tensor(t)]
        result = original(*args)
        outputs = [digest(args[0]), digest(args[1])] if result is None else [digest(result)]
        row = dict(name=name, shape=list(args[0].shape), inputs=inputs, outputs=outputs)
        with (Path(os.environ["NANOCHAT_BASE_DIR"])/"stages.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        return result
    setattr(audit_optim, name, traced)
for name in ("_prepare_fp32", "_polar_batched", "_scale_fp32", "_apply_fp32"):
    trace_optimizer_stage(name)
"""


def assert_muon_trace(full, part):
    """Detect the first divergent intermediate, even if the parameter later rounds identically."""
    def read(folder):
        return [json.loads(line) for line in (folder/"stages.jsonl").read_text().splitlines()]

    expected, actual = read(full), read(part)
    config = json.loads((full/"base_checkpoints/trajectory/meta_000001.json").read_bytes())["model_config"]
    projection = [1, config["n_embd"], config["ffn_hidden_dim"]]
    assert len(expected) == len(actual) and len(expected) % 4 == 0
    per_step = len(expected)//4
    names = ["_prepare_fp32", "_polar_batched", "_scale_fp32", "_apply_fp32"]
    assert per_step and per_step % len(names) == 0
    for step in range(4):
        start = step*per_step
        group = expected[start:start+per_step]
        assert [r["name"] for r in group] == names*(per_step//len(names))
        # The wide projection was the first failure after restarting at step 2.
        assert any(r["name"] == "_prepare_fp32" and r["shape"] == projection for r in group)
        for i, row in enumerate(group):
            observed = actual[start+i]
            for key in ("name", "shape", "inputs", "outputs"):
                assert row[key] and row[key] == observed[key], (step+1, i, row["name"], key)


@pytest.mark.skipif(os.getenv("NANOCHAT_TEST_GPU_FOUR") != "1", reason="explicit GPU trajectory opt-in")
@pytest.mark.parametrize("attention", ["mha", "dsa", "gqa-2"])
def test_gpu_four(tmp_path, monkeypatch, attention):
    _run_four(tmp_path, monkeypatch, attention, trace=os.getenv("NANOCHAT_TRACE_MUON") == "1")


@pytest.mark.skipif(os.getenv("NANOCHAT_TEST_GPU_FOUR") != "1", reason="explicit GPU trajectory opt-in")
def test_compiled_mha_muon_intermediates_survive_restart(tmp_path, monkeypatch):
    # The strict policy forces eager execution and would conceal this regression.
    monkeypatch.delenv("NANOCHAT_STRICT_REPLAY", raising=False)
    _run_four(tmp_path, monkeypatch, "mha", trace=True)


def _run_four(tmp_path, monkeypatch, attention, *, trace):
    assert torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0] > 8*1024**3
    # The existing harness imports the optimizer via _OBSERVE before stubbing
    # compilation of the model. Keep that order identical for both policies.
    hook = "torch.cuda.set_per_process_memory_fraction(.04)\n" + trajectory._OBSERVE
    if trace:
        hook += _TRACE
    full, part, args = trajectory._prepare(tmp_path, monkeypatch, hook)
    args[args.index("--device-type=cpu")] = "--device-type=cuda"
    args.extend(["--cuda-graph=off", "--compute-dtype=float32"])
    if attention == "gqa-2":
        args.remove("--attention=mha")
        args.remove("--aspect-ratio=64")
        args.extend(["--aspect-ratio=256", "--attention=gqa-2", "--ffn-activation=swiglu"])
    if attention == "dsa":
        args.remove("--attention=mha")
        args.remove("--attention-dropout=.2")
        args.extend(["--attention=dsa", "--dsa-top-k=128", "--dsa-score-gap=4"])

    def run(root, extra=()):
        result = base._run_training([*args, *extra], base_dir=root, send_signal=False, offline=True)
        assert result.returncode == 0, result.stdout[-1500:]+result.stderr[-2000:]

    run(full)
    with monkeypatch.context() as env:
        env.setenv("EXIT_AT_TWO", "1")
        run(part)
    boundary = part/"base_checkpoints/trajectory"
    assert trajectory.checkpoints.find_last_step(boundary, purpose="resume") == 2
    assert json.loads((boundary/"meta_000002.json").read_bytes())["optimization_run"]["status"] == "signal_stopped"
    run(part, ["--resume-from-step=2"])
    report = resume(tmp_path)
    print(json.dumps(report["observations"]))
    (tmp_path/"audit.json").write_text(json.dumps(report))
    if trace:
        assert_muon_trace(full, part)
    previous = None
    for step in range(1, 5):
        gradients = torch.load(full/f"observed-{step}.pt", map_location="cpu", weights_only=True)
        active = [g for group in gradients for g in group if g is not None]
        assert active and all(torch.isfinite(g).all() for g in active)
        assert any(g.count_nonzero() for g in active)
        weights = torch.load(full/f"base_checkpoints/trajectory/model_{step:06}.pt",
                             map_location="cpu", weights_only=True)["model_state_dict"]
        projection = weights["transformer.h.0.mlp.c_proj.weight"]
        assert torch.isfinite(projection).all()
        if previous is not None:
            assert not torch.equal(previous, projection)
        previous = projection
        a, b = [json.loads((folder/f"base_checkpoints/trajectory/meta_{step:06}.json").read_bytes())
                for folder in (full, part)]
        assert a["loop_state"]["torch_rng_states"][0]["cuda"] is not None
        for name in ("dataloader", "training_schedule", "val_bpb", "model_config", "amp_scaler"):
            trajectory._exact(a[name], b[name])
        for name in ("smooth_train_loss", "torch_rng_states", "cumulative_data_metrics"):
            trajectory._exact(a["loop_state"][name], b["loop_state"][name])
        trajectory._exact(*[json.loads((folder/f"observed-{step}.json").read_bytes()) for folder in (full, part)])
    assert all(not row["differences"] for row in report["observations"])
