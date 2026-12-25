"""Cross-backend release test for the rejected DSA candidate.

Run explicitly with pytest on this file. The default device is CPU. Each backend
must first pass a 4 vs 2+2 byte replay, then pass the independent update gate.
"""
import json
import os
from pathlib import Path
import subprocess

import torch

import test_base_four_step_resume as fixture
from frontier_replay import verify
from test_base_four_step_resume import _exact, checkpoints


_TRACE = """
from nanochat.attention.dsa import DeepSeekSparseAttention as Sparse
dispatches = 0
implementation = getattr(Sparse, expected_method)
def observe_dispatch(self, *args, **kwargs):
    global dispatches
    if self.training and torch.is_grad_enabled():
        dispatches += 1
    return implementation(self, *args, **kwargs)
setattr(Sparse, expected_method, observe_dispatch)
record_step = MuonAdamW.step
def require_dispatch(self, *args, **kwargs):
    global dispatches
    assert dispatches > 0, expected_method
    dispatches = 0
    return record_step(self, *args, **kwargs)
MuonAdamW.step = require_dispatch
"""


def _stage_candidate(tmp_path, monkeypatch):
    # Only the fresh training subprocesses import this copy. Never apply a
    # rejected patch to the caller's checkout or traverse its data directories.
    repo = Path(__file__).resolve().parents[1]
    work = tmp_path / "source"
    for package in ("nanochat", "scripts"):
        for src in (repo / package).rglob("*.py"):
            dst = work / src.relative_to(repo)
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    patch = repo / "experiments/frontier_dsa/candidate.patch"
    subprocess.run(["git", "apply", "--include=nanochat/attention/dsa.py",
                    "--include=scripts/training_cli.py", "--include=scripts/base_train.py",
                    str(patch)], cwd=work, check=True,
                   env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(tmp_path)))
    paths = (str(work), str(repo), os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))
    monkeypatch.chdir(work)


def _read(root, step):
    folder = root / "full"
    path = folder / "base_checkpoints" / "trajectory"
    weights, opt, meta, _ = checkpoints.load_checkpoint_with_tokenizer(
        path, step, torch.device("cpu"), load_optimizer=True)
    inputs = json.loads((folder / f"observed-{step}.json").read_bytes())
    gradients = torch.load(folder / f"observed-{step}.pt", map_location="cpu", weights_only=True)
    return weights, opt, meta, inputs, gradients


def test_cross_backend_4097_updates(tmp_path, monkeypatch):
    _stage_candidate(tmp_path, monkeypatch)
    device = os.environ.get("NANOCHAT_DSA_REPRO_DEVICE", "cpu")
    assert device in ("cpu", "cuda")
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
    roots = [tmp_path / "reference", tmp_path / "candidate"]
    prepare = fixture._prepare

    def same_data(root, mp, hook):
        # The exact cursor includes paths and file signatures. Both processes
        # must actually read the same files, even when the bytes are identical.
        method = "_gather" if root == roots[0] else "_block_attention"
        full, part, flags = prepare(root, mp, hook + f"\nexpected_method = {method!r}\n" + _TRACE)
        i = flags.index(f"--dataset-path={root / 'dataset'}")
        flags[i] = f"--dataset-path={roots[0] / 'dataset'}"
        return full, part, flags

    monkeypatch.setattr(fixture, "_prepare", same_data)
    previous = []
    for backend, root in zip(("torch", "dsa-block"), roots):
        verify(root, 4, device, True, backend, 4097)
        path = root / "full/base_checkpoints/trajectory/model_000000.pt"
        previous.append(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
    _exact(*previous)
    errors = []

    def compare(field, left, right):
        try:
            torch.testing.assert_close(right, left, atol=1e-6, rtol=1e-4)
        except AssertionError as exc:
            errors.append(f"step {step} {field}: {exc}")

    for step in range(1, 5):
        a, b = [_read(root, step) for root in roots]
        assert [r[2]["training_policy"]["full_sequence_backend"] for r in (a, b)] == ["torch", "dsa-block"]
        for key in ("valid_targets", "consumed", "rng", "lr_multiplier", "learning_rates"):
            _exact(a[3][key], b[3][key])
        for key in ("dataloader", "training_schedule", "optimizer_group_initial_lrs", "amp_scaler"):
            _exact(a[2][key], b[2][key])
        _exact(a[2]["loop_state"]["torch_rng_states"], b[2]["loop_state"]["torch_rng_states"])
        compare("loss", *(r[3]["loss_nats_sum"]/r[3]["valid_targets"] for r in (a, b)))
        compare("gradient", a[4], b[4])
        updates = [{k: v.double() - old[k].double() for k, v in r[0].items()}
                   for r, old in zip((a, b), previous)]
        print("step", step, "max abs update difference",
              max((v - updates[1][k]).abs().max().item() for k, v in updates[0].items()))
        compare("update", *updates)
        compare("weights", a[0], b[0])
        compare("optimizer", a[1]["state"], b[1]["state"])
        previous = [a[0], b[0]]
    assert not errors, "\n".join(errors)
