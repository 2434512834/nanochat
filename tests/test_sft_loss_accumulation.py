"""Loss statistics must not abort a valid multi-microbatch update."""
import pytest
import torch

import test_sft_trajectory as trajectory


# Adding a detached constant leaves the optimizer's input gradients unchanged.
_INJECT = """
from nanochat.gpt import GPT
_original = GPT.forward
def _forward(self, inputs, targets=None, **kwargs):
    value = _original(self, inputs, targets, **kwargs)
    if self.training and torch.is_grad_enabled() and targets is not None:
        if kwargs["loss_reduction"] == "sum":
            value = value + value.new_tensor(3e38)
        else:
            value = value + targets.ne(-1).reshape_as(value) * value.new_tensor(1e37)
        assert value.isfinite().all()
    return value
GPT.forward = _forward
"""


@pytest.mark.parametrize("weighted", [False, True])
def test_finite_microbatches_can_exceed_fp32_window_sum(tmp_path, weighted, monkeypatch):
    args, reference, large = trajectory._prepare_run(tmp_path, False)
    args[args.index("--total-batch-size=64")] = "--total-batch-size=128"
    args[args.index("--num-iterations=2")] = "--num-iterations=1"
    if weighted:
        args.extend(["--loss-mode=token_weighted", "--region-loss-weight=answer=2"])
    result = trajectory._run(args, reference)
    assert result.returncode == 0, result.stdout + result.stderr
    script = trajectory._RUN_SFT.replace("runpy.run_module(", _INJECT + "runpy.run_module(")
    monkeypatch.setattr(trajectory, "_RUN_SFT", script)
    result = trajectory._run(args, large)
    assert result.returncode == 0, result.stdout + result.stderr
    (update,) = trajectory._updates(large)
    step, count, total, _, _, sparse, dense = update
    assert step == 1 and sparse + dense == 2
    assert total > torch.finfo(torch.float32).max
    assert total == pytest.approx(count * 1e37 if weighted else 6e38, rel=1e-7)
    checkpoints = [trajectory.load_checkpoint_with_tokenizer(
        root / "chatsft_checkpoints" / "trajectory", step, "cpu", load_optimizer=True,
    ) for root in (reference, large)]
    for index in (0, 1):  # model and optimizer
        trajectory._assert_identical(checkpoints[0][index], checkpoints[1][index])
