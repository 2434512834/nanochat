"""Single-device training regressions through the project's AdamW update."""

import pytest
import torch

from nanochat.optim import MuonAdamW, NonFiniteGradientError


def make_optimizer(*params):
    return MuonAdamW([dict(kind="adamw", params=list(params), lr=0.01,
                           betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_precision_training(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    weight = torch.nn.Parameter(torch.eye(8, device="cuda"))
    inputs = torch.eye(8, device="cuda")
    optimizer = make_optimizer(weight)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    losses = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            output = inputs @ weight
            assert output.dtype == dtype
            loss = output.float().square().mean()
        losses.append(loss.item())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert torch.isfinite(weight.grad).all()
        scaler.step(optimizer)
        scaler.update()
        assert torch.isfinite(weight).all()
    assert losses[0] > losses[1] > losses[2]


def test_global_clipping_before_adam_moments():
    a, b = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    optimizer = make_optimizer(a, b)
    optimizer.set_gradient_policy(1.0)
    (3 * a + 4 * b).sum().backward()
    optimizer.step()
    assert optimizer.last_step_stats["global_grad_norm"] == pytest.approx(5.0)
    for param, expected in [(a, 0.06), (b, 0.08)]:
        assert optimizer.state[param]["exp_avg"].item() == pytest.approx(expected)


def test_nan_in_later_gradient_blocks_entire_update():
    a, b = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
    optimizer = make_optimizer(a, b)
    optimizer.set_gradient_policy(1.0)
    (a + b * float("nan")).sum().backward()
    with pytest.raises(NonFiniteGradientError):
        optimizer.step()
    assert a.item() == b.item() == 1.0
    assert not optimizer.state


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.usefixtures("fresh_compilation_cache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compiled_gpt_training(dtype):
    from nanochat.common import compute_dtype_name
    from nanochat.gpt import GPT, GPTConfig

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    config = GPTConfig(sequence_len=32, vocab_size=256, n_layer=2, n_head=2,
                       n_kv_head=2, n_embd=128, compute_dtype=compute_dtype_name(dtype))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(42)
        with torch.device("cuda"):
            model = GPT(config)
            model.init_weights()
    model.configure_attention_backend(torch.device("cuda"), "sdpa")
    optimizer = model.setup_optimizer(embedding_lr=0.001, matrix_lr=0.001,
                                      unembedding_lr=0.0003, scalar_lr=0.001)
    optimizer.set_gradient_policy(0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024)
    compiled = torch.compile(model, dynamic=False)
    if compiled is model:
        pytest.skip("Requires torch.compile enabled")
    tokens = torch.arange(66, device="cuda").reshape(2, 33)
    losses = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = compiled(tokens[:, :-1], tokens[:, 1:])
        losses.append(loss.item())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        stats = optimizer.last_step_stats
        assert stats["clipped"]
        assert stats["global_grad_norm"] * stats["clip_coefficient"] == pytest.approx(0.01)
    assert losses[-1] < losses[0]
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    loss = compiled(tokens[:, :-1], tokens[:, 1:])
    scaler.scale(loss * float("nan")).backward()
    scaler.unscale_(optimizer)
    with pytest.raises(NonFiniteGradientError):
        optimizer.step()
    for param, saved in zip(model.parameters(), before):
        assert torch.isfinite(param).all()
        assert torch.equal(param, saved)


def _check_distributed_scaler(rank, store):
    import torch.distributed as dist
    from nanochat.common import unscale_and_check_overflow
    from nanochat.training_routes.metric_reduction import max_across_ranks

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        values = [rank + 1e-10, 1 - rank]
        assert max_across_ranks(values, distributed=True, device="cpu") == [1 + 1e-10, 1]
        weight = torch.nn.Parameter(torch.ones(1))
        optimizer = make_optimizer(weight)
        scaler = torch.amp.GradScaler("cpu", init_scale=8)
        for overflow in (True, False):
            optimizer.zero_grad(set_to_none=True)
            multiplier = float("inf") if overflow and rank == 1 else 2.
            scaler.scale(weight.sum() * multiplier).backward()
            assert unscale_and_check_overflow(scaler, optimizer, distributed=True) is overflow
            if overflow:
                scaler.update()
                assert scaler.get_scale() == 4 and not optimizer.state
            else:
                assert weight.grad.item() == 2.
    finally:
        dist.destroy_process_group()


def test_remote_overflow_lowers_scale_on_all_ranks_before_retry(tmp_path):
    torch.multiprocessing.spawn(_check_distributed_scaler,
                                args=((tmp_path / "store").as_uri(),), nprocs=2)
