import math

import pytest
import torch

from nanochat.model.flash_attention import attention_backend
from nanochat.model.gpt_optimizer import build_adamw_optimizer
from nanochat.runtime.training_runtime import compile_base_training_model
from scripts.base import rtx3090_benchmark as bench
from scripts.checkpoint.migrate_qkv import convert_tensors


pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]
DEVICE = torch.device("cuda")


def _args(root, *, accumulation=2):
    return bench.build_parser().parse_args([
        "--output", str(root / "report.json"), "--batch-size", "4", "--sequence-length", "128",
        "--accumulation", str(accumulation), "--layers", "2", "--width", "128", "--head-dim", "32",
        "--gqa-group-size", "2", "--vocab-size", "512", "--local-window", "32",
    ])


def _optimizer_slots(model, optimizer, field):
    tensors = {name: optimizer.state[parameter][field] for name, parameter in model.named_parameters()}
    if model.config.qkv_fusion:
        tensors = convert_tensors(tensors, model.config, fused=False)
    return {name: tensor.detach().float().cpu() for name, tensor in tensors.items()}


@pytest.mark.parametrize("candidate", ["H", "J", "both"])
def test_bf16_chunking_and_qkv_preserve_adamw_update_trajectory(tmp_path, monkeypatch, candidate):
    monkeypatch.setitem(bench.VARIANTS, "both", {"qkv_fusion": True, "loss_impl": "chunked"})
    args = _args(tmp_path)
    cases = ("A", candidate)
    bench.fixture(tmp_path, args)
    options = [bench.VARIANTS[case] for case in cases]
    reference, actual = [bench.make_model(args, case, DEVICE, torch.bfloat16) for case in cases]
    assert reference[1] == actual[1]
    models = [reference[0], actual[0]]
    optimizers = [build_adamw_optimizer(model, lr=3e-4) for model in models]
    before = [bench.canonical_tensors(model, "weight") for model in models]
    torch.testing.assert_close(*before, atol=0, rtol=0)
    batches = [bench.loader(tmp_path, args, DEVICE, "train") for _ in cases]
    try:
        with attention_backend("sdpa"):
            for step in range(3):
                traces = []
                for model, optimizer, source, config in zip(models, optimizers, batches, options, strict=True):
                    snapshots = []
                    result = bench.train_step(model, model, optimizer, torch.amp.GradScaler("cuda", enabled=False),
                                              source, args, config, DEVICE, samples=snapshots)
                    traces.append((result, snapshots))
                for left, right in zip(traces[0][1], traces[1][1], strict=True):
                    for key in left:
                        torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
                assert math.isclose(traces[0][0]["loss"], traces[1][0]["loss"], abs_tol=1e-5, rel_tol=0.002)
                gradients = [bench.canonical_tensors(model, "gradient") for model in models]
                grads = bench.comparison(*gradients, 1e-5, .02)
                assert grads["passed"], (step, grads)
                norms = [torch.linalg.vector_norm(torch.cat([value.flatten() for value in group.values()]))
                         for group in gradients]
                torch.testing.assert_close(*norms, atol=1e-5, rtol=.02)
                after = [bench.canonical_tensors(model, "weight") for model in models]
                changes = [{key: state[key] - old[key] for key in state}
                           for state, old in zip(after, before, strict=True)]
                updates = bench.comparison(*changes, 1e-5, .02)
                assert updates["passed"], (step, updates)
                for field in ("exp_avg", "exp_avg_sq"):
                    slots = [_optimizer_slots(m, o, field) for m, o in zip(models, optimizers, strict=True)]
                    assert bench.comparison(*slots, 1e-5, .02)["passed"]
                before = after
    finally:
        for loader in batches:
            loader.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("accumulation", [1, 2])
def test_reduce_overhead_graph_replays_preserve_accumulated_results(dtype, accumulation):
    # Each parameterized case models an independent BASE process. Inductor's
    # cached legacy graph callables otherwise retain the previous model addresses.
    torch.compiler.reset()
    torch.manual_seed(53)
    layer = torch.nn.Linear(8, 4, bias=False, device=DEVICE, dtype=dtype)
    reference = torch.nn.Linear(8, 4, bias=False, device=DEVICE, dtype=dtype)
    reference.load_state_dict(layer.state_dict())
    compiled = compile_base_training_model(layer, mode="reduce-overhead", device=DEVICE)
    optimizers = [torch.optim.SGD(model.parameters(), lr=.125) for model in (reference, layer)]
    # Binary fractions make this FP32/BF16 comparison exact through SGD's update.
    inputs = [torch.randint(-2, 3, (4, 8), device=DEVICE).to(dtype) / 16
              for _ in range(5 * accumulation)]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        for step in range(5):
            observations = []
            for model, parameter, optimizer in zip((reference, compiled), (reference, layer), optimizers, strict=True):
                optimizer.zero_grad(set_to_none=True)
                values = []
                for rows in inputs[step * accumulation:(step + 1) * accumulation]:
                    loss = model(rows).float().sum() / accumulation
                    values.append(loss.detach().clone())
                    loss.backward()
                observations.append((torch.stack(values), parameter.weight.grad.clone()))
                optimizer.step()
            torch.testing.assert_close(*observations, atol=0, rtol=0)
            torch.testing.assert_close(reference.weight, layer.weight, atol=0, rtol=0)
        torch.cuda.synchronize()
    assert any("cudaGraphLaunch" in event.key for event in trace.key_averages())
