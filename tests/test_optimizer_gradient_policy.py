"""Global gradient checks for the sharded MuonAdamW optimizer.

Run in the project's WSL Python environment. Gloo exercises the same gradient
ownership and collective ordering without compiling the optimizer update kernels.
"""

from datetime import timedelta
import inspect
import math
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.optim import MuonAdamW, NonFiniteGradientError


def _make_optimizer(rank):
    small = torch.nn.Parameter(torch.zeros(2))
    large = torch.nn.Parameter(torch.zeros(1024, 1))
    muon = [torch.nn.Parameter(torch.zeros(2, 2)) for _ in range(3)]
    groups = [
        dict(kind="adamw", params=[small], lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0),
        dict(kind="adamw", params=[large], lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0),
        dict(kind="muon", params=muon, lr=0.01, momentum=0.9, ns_steps=5, beta2=0.9, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(groups)
    small.grad = torch.tensor([3.0, 4.0] if rank == 0 else [5.0, 12.0])
    large.grad = torch.full_like(large, 1.0 if rank == 0 else 2.0)
    for i, param in enumerate(muon):
        param.grad = torch.full_like(param, float(i + 1 + 2 * rank))
    return optimizer, [small, large, *muon]


@pytest.mark.parametrize("steps", [0, -1, 6, 7, 9, True, 3.0, None])
def test_muon_rejects_invalid_steps_before_update(steps):
    optimizer, params = _make_optimizer(0)
    saved = optimizer.state_dict()
    saved["param_groups"][-1]["ns_steps"] = steps
    with pytest.raises(ValueError, match="ns_steps"):
        optimizer.load_state_dict(saved)
    assert optimizer.param_groups[-1]["ns_steps"] == 5
    optimizer.param_groups[-1]["ns_steps"] = steps
    with pytest.raises(ValueError, match="ns_steps"):
        MuonAdamW(optimizer.param_groups)
    with pytest.raises(ValueError, match="ns_steps"):
        optimizer.step()
    assert not optimizer.state
    assert all(torch.count_nonzero(p) == 0 for p in params)


def test_muon_restore_requires_explicit_steps_change():
    optimizer, params = _make_optimizer(0)
    buffer = torch.ones(3, 2, 2)
    optimizer.state[params[2]]["momentum_buffer"] = buffer
    source, _ = _make_optimizer(0)
    saved = source.state_dict()
    saved["param_groups"][0]["lr"] = 0.5
    saved["param_groups"][-1]["ns_steps"] = 3
    with pytest.raises(ValueError, match="group 2 ns_steps mismatch: checkpoint=3, current=5"):
        optimizer.load_state_dict(saved, allow_muon_precision_change=True)
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert optimizer.param_groups[-1]["ns_steps"] == 5
    assert optimizer.state[params[2]]["momentum_buffer"] is buffer
    optimizer.load_state_dict(saved, allow_muon_ns_steps_change=True)
    assert optimizer.param_groups[-1]["ns_steps"] == 3


@pytest.mark.parametrize("missing", [True, False])
def test_muon_restore_steps_override_still_validates(missing):
    optimizer, _ = _make_optimizer(0)
    saved = optimizer.state_dict()
    group = saved["param_groups"][-1]
    if missing:
        del group["ns_steps"]
    else:
        group["ns_steps"] = 9
    with pytest.raises(ValueError, match="group 2.*ns_steps"):
        optimizer.load_state_dict(saved, allow_muon_ns_steps_change=True)
    assert optimizer.param_groups[-1]["ns_steps"] == 5


def _without_fused_updates(optimizer, monkeypatch):
    """Capture update inputs after clipping, avoiding CPU compiler warmup."""
    captured = []

    def capture_adamw(group, info, gather_list, rank, world_size):
        for param in group["params"]:
            captured.append(info["param_infos"][param]["grad_slice"].clone())

    def capture_muon(group, info, gather_list, rank):
        count = min(info["chunk_size"], max(0, len(group["params"]) - rank * info["chunk_size"]))
        captured.append(info["grad_chunk"][:count].clone())

    monkeypatch.setattr(optimizer, "_compute_adamw", capture_adamw)
    monkeypatch.setattr(optimizer, "_compute_muon", capture_muon)
    return captured


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA batched norm path")
def test_cuda_mixed_gradient_norm_and_nonfinite(monkeypatch):
    optimizer, params = _make_optimizer(0)
    for p in params:
        dtype = torch.bfloat16 if p is params[1] else torch.float32
        p.data = p.data.to(device="cuda", dtype=dtype)
        p.grad = p.grad.to(p)
    captured = _without_fused_updates(optimizer, monkeypatch)
    norm = math.sqrt(25 + 1024 + 4 * (1 + 4 + 9))
    optimizer.set_gradient_policy(norm / 2)
    optimizer.step()
    assert optimizer.last_step_stats["global_grad_norm"] == pytest.approx(norm)
    torch.testing.assert_close(captured[0], torch.tensor([1.5, 2.0], device="cuda"))
    assert captured[1].eq(0.5).all()
    assert captured[2][-1].eq(1.5).all()
    captured.clear()
    params[-1].grad.fill_(float("nan"))
    with pytest.raises(NonFiniteGradientError):
        optimizer.step()
    assert not captured


def _distributed_worker(rank, store_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        # Small AdamW: AVG [4, 8] counted once = 80.
        # Large AdamW: AVG 1.5 over 1024 elements = 2304.
        # Muon: AVG [2, 3, 4], each with four elements = 116.
        # Total squared norm = 2500, hence global norm = 50.
        for threshold, expected_coefficient in ((None, 1.0), (25.0, 0.5)):
            optimizer, params = _make_optimizer(rank)
            captured = _without_fused_updates(optimizer, pytest.MonkeyPatch())
            optimizer.set_gradient_policy(threshold)
            optimizer.step()
            stats = optimizer.last_step_stats
            assert stats["global_grad_norm"] == pytest.approx(50.0)
            assert stats["clip_coefficient"] == pytest.approx(expected_coefficient)
            assert stats["clipped"] is (threshold is not None)
            torch.testing.assert_close(captured[0], torch.tensor([4.0, 8.0]) * expected_coefficient)
            torch.testing.assert_close(captured[1], torch.full((512, 1), 1.5 * expected_coefficient))
            if rank == 0:
                torch.testing.assert_close(captured[2][0], torch.full((2, 2), 2.0 * expected_coefficient))
                torch.testing.assert_close(captured[2][1], torch.full((2, 2), 3.0 * expected_coefficient))
            else:
                assert captured[2].shape == (1, 2, 2)  # padded row is excluded
                torch.testing.assert_close(captured[2][0], torch.full((2, 2), 4.0 * expected_coefficient))
            assert all(torch.equal(p, torch.zeros_like(p)) for p in params)
            assert not optimizer.state

        # A nonfinite value in the last Muon group must stop every rank before
        # even the first AdamW parameter or optimizer state is changed.
        for invalid_value in (float("nan"), float("inf")):
            optimizer, params = _make_optimizer(rank)
            optimizer.state[params[0]]["step"] = 7
            optimizer._compute_adamw = lambda *args: pytest.fail("update ran before finite check")
            optimizer._compute_muon = lambda *args: pytest.fail("update ran before finite check")
            if rank == 1:
                params[-1].grad[0, 0] = invalid_value
            before = [p.detach().clone() for p in params]
            with pytest.raises(NonFiniteGradientError):
                optimizer.step()
            assert optimizer.last_step_stats is None
            assert all(torch.equal(p, old) for p, old in zip(params, before))
            assert optimizer.state[params[0]]["step"] == 7
            assert len(optimizer.state) == 1

        from nanochat.checkpoint_manager import optimizer_restore_guard

        with pytest.raises(ValueError, match="rank 1: ValueError: bad shard"):
            with optimizer_restore_guard("SFT"):
                if rank == 1:
                    raise ValueError("bad shard")
        with optimizer_restore_guard("Base"):
            pass

        # A single rank can invalidate a previously valid layout. All ranks
        # must fail before launching parameter collectives, even for group 0.
        for change in ("muon", "adamw", "empty"):
            optimizer, params = _make_optimizer(rank)
            optimizer._validate_step_inputs(2)
            if rank == 1:
                if change == "empty":
                    optimizer.param_groups[0]["params"].clear()
                else:
                    param = params[-1] if change == "muon" else params[1]
                    shape = (3, 2) if change == "muon" else (1025, 1)
                    with torch.no_grad():
                        param.set_(torch.zeros(shape))
                    param.grad = torch.ones_like(param)
            optimizer._reduce_adamw = lambda *args: pytest.fail("unexpected reduction")
            optimizer._reduce_muon = lambda *args: pytest.fail("unexpected reduction")
            with pytest.raises(ValueError, match="Muon group|divisible|empty group|peer rank"):
                optimizer.step()
            assert not optimizer.state

        # Replicated AdamW, sharded AdamW and Muon must all vote on missing
        # gradients before any rank enters a parameter collective.
        for parameter_index in (0, 1, -1):
            optimizer, params = _make_optimizer(rank)
            if rank == 1:
                params[parameter_index].grad = None
            optimizer._reduce_adamw = lambda *args: pytest.fail("reduction ran before input check")
            optimizer._reduce_muon = lambda *args: pytest.fail("reduction ran before input check")
            with pytest.raises(ValueError, match="gradient"):
                optimizer.step()
            assert optimizer.last_step_stats is None
            assert not optimizer.state

        optimizer, _ = _make_optimizer(rank)
        if rank == 1:
            optimizer.param_groups[-1]["lr"] = 1e100
        optimizer._reduce_adamw = lambda *args: pytest.fail("reduction ran before input check")
        optimizer._reduce_muon = lambda *args: pytest.fail("reduction ran before input check")
        with pytest.raises(ValueError, match="learning rate|hyperparameter"):
            optimizer.step()
        assert not optimizer.state
    finally:
        dist.destroy_process_group()


def test_two_rank_global_norm_clip_and_preupdate_rejection(tmp_path):
    mp.spawn(_distributed_worker, args=(str(tmp_path / "optimizer-store"),), nprocs=2, join=True)


def _wide_average_worker(rank, store_path):
    from nanochat.distributed.reducer import wrap_ddp

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        for dtype in (torch.float32, torch.bfloat16):
            optimizer, params = _make_optimizer(rank)
            for param in params:
                param.data = param.data.to(dtype)
                param.grad = torch.full_like(param, 2e38)
            check_norm = optimizer._check_and_clip_reduced_gradients

            def check_inputs(infos, rank, world):
                grads = [info["grad_slice"] for group in infos[:2] for info in group["param_infos"].values()]
                grads.append(infos[2]["grad_chunk"][0])
                for grad in grads:
                    assert grad.dtype == dtype
                    assert grad.eq(torch.tensor(2e38, dtype=dtype)).all()
                return check_norm(infos, rank, world)

            optimizer._check_and_clip_reduced_gradients = check_inputs
            with pytest.raises(NonFiniteGradientError, match="gradient norm"):
                optimizer.step()
            assert not optimizer.state

            model = torch.nn.Linear(1, 1, bias=False, dtype=dtype)
            model.weight.data.fill_(1)
            optimizer = MuonAdamW([dict(kind="adamw", params=[model.weight], lr=.01,
                                        betas=(.9, .95), eps=1e-8, weight_decay=0.)])
            wrapped, _ = wrap_ddp(model, optimizer, torch.device("cpu"), 1)
            wrapped(torch.full((1, 1), 2e38, dtype=dtype)).sum().backward()
            assert torch.equal(model.weight.grad, torch.full_like(model.weight, 2e38))
    finally:
        dist.destroy_process_group()


def test_gloo_native_and_ddp_average_without_gradient_sum_overflow(tmp_path):
    mp.spawn(_wide_average_worker, args=(str(tmp_path / "wide-mean-store"),), nprocs=2, join=True)


def _zero2_optimizer_replay(rank, root, backend):
    from nanochat import optim

    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(83)
    root = Path(root)
    for name in ("adamw_step_fused", "muon_step_fused"):
        setattr(optim, name, inspect.unwrap(getattr(optim, name)))

    def build(worker):
        opt, params = _make_optimizer(worker)
        for param in params:
            grad = param.grad
            param.grad = None
            param.data = param.detach().to(device)
            param.grad = grad.to(device)
        return opt, params

    def step(opt, params, gradients, factor):
        for param, grad in zip(params, gradients, strict=True):
            param.grad = grad * factor
        opt.step()

    reference, ref_params = build(0)
    _, peer_params = build(1)
    average = [(a.grad + b.grad) / 2 for a, b in zip(ref_params, peer_params, strict=True)]
    for factor in (1., .5):
        step(reference, ref_params, average, factor)
    opt, params = build(rank)
    gradients = [p.grad.clone() for p in params]
    dist.init_process_group(backend, init_method=(root / "optimizer-store").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        step(opt, params, gradients, 1.)
        shard = root / f"rank-{rank}.pt"
        torch.save({"params": [p.detach() for p in params], "optimizer": opt.state_dict()}, shard)
        step(opt, params, gradients, .5)
        restored, replacement = build(rank)
        custody = torch.load(shard, map_location=device, weights_only=True)
        with torch.no_grad():
            for parameter, weight in zip(replacement, custody["params"], strict=True):
                parameter.copy_(weight)
        restored.load_state_dict(custody["optimizer"], require_initialized=True, synchronize=True)
        step(restored, replacement, gradients, .5)
        torch.testing.assert_close(restored.state_dict()["state"], opt.state_dict()["state"], atol=0, rtol=0)
        for trained, resumed, expected in zip(params, replacement, ref_params, strict=True):
            torch.testing.assert_close(trained, resumed, atol=0, rtol=0)
            torch.testing.assert_close(resumed, expected, atol=2e-6, rtol=1e-4)
            assert torch.count_nonzero(resumed) > 0
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", [
    "gloo",
    pytest.param("nccl", marks=pytest.mark.skipif(
        not dist.is_nccl_available() or torch.cuda.device_count() < 2,
        reason="requires two visible CUDA GPUs and NCCL")),
])
def test_zero2_updates_and_per_rank_optimizer_replay(tmp_path, backend):
    mp.spawn(_zero2_optimizer_replay, args=(str(tmp_path), backend), nprocs=2, join=True)


@pytest.mark.parametrize(("field", "invalid"), [
    ("lr", 1e100), ("lr", float("nan")), ("lr", -0.01),
    ("weight_decay", float("inf")), ("weight_decay", -0.1),
])
def test_invalid_later_group_leaves_all_parameters_and_optimizer_state_untouched(field, invalid):
    optimizer, params = _make_optimizer(rank=0)
    optimizer.param_groups[1][field] = invalid
    before = [param.detach().clone() for param in params]
    with pytest.raises(ValueError, match=r"group 1 .*invalid learning rate or weight decay"):
        optimizer.step()
    assert all(torch.equal(param, value) for param, value in zip(params, before))
    assert not optimizer.state
    assert optimizer.last_step_stats is None


def test_single_rank_norm_and_clip_use_one_scalar_read(monkeypatch):
    optimizer, _ = _make_optimizer(rank=0)
    captured = _without_fused_updates(optimizer, monkeypatch)
    # Squared norm: [3, 4] -> 25; 1024 ones -> 1024; three
    # 2x2 Muon gradients [1, 2, 3] -> 4 * (1 + 4 + 9) = 56.
    norm = math.sqrt(1105)
    optimizer.set_gradient_policy(norm / 2)
    original_item = torch.Tensor.item
    scalar_reads = []

    def count_item(tensor):
        scalar_reads.append(1)
        return original_item(tensor)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", count_item)
        optimizer.step()

    assert len(scalar_reads) == 1
    assert optimizer.last_step_stats["global_grad_norm"] == pytest.approx(norm)
    assert optimizer.last_step_stats["clip_coefficient"] == pytest.approx(0.5)
    assert optimizer.last_step_stats["clipped"] is True
    torch.testing.assert_close(captured[0], torch.tensor([3.0, 4.0]) * 0.5)
    torch.testing.assert_close(captured[1], torch.full((1024, 1), 0.5))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_single_rank_nonfinite_gradient_rejected_before_update(monkeypatch, invalid):
    optimizer, params = _make_optimizer(rank=0)
    params[-1].grad[0, 0] = invalid
    monkeypatch.setattr(optimizer, "_compute_adamw", lambda *args: pytest.fail("update started"))
    monkeypatch.setattr(optimizer, "_compute_muon", lambda *args: pytest.fail("update started"))
    with pytest.raises(NonFiniteGradientError):
        optimizer.step()
    assert optimizer.last_step_stats is None
    assert all(torch.equal(param, torch.zeros_like(param)) for param in params)
    assert not optimizer.state


@pytest.mark.parametrize("invalid", [0, -1, float("nan"), float("inf"), True, "abc"])
def test_invalid_clip_threshold_rejected(invalid):
    optimizer, _ = _make_optimizer(rank=0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        optimizer.set_gradient_policy(invalid)
    assert optimizer.max_grad_norm is None


@pytest.mark.parametrize("key", ["momentum_buffer", "second_momentum_buffer"])
@pytest.mark.parametrize("warm_start", [False, True])
def test_invalid_muon_checkpoint_rejected_before_restore(key, warm_start):
    optimizer, _ = _make_optimizer(rank=0)
    saved = optimizer.state_dict()
    first_id = saved["param_groups"][-1]["params"][0]
    saved["state"][first_id] = {key: torch.zeros(1, 2, 2)}
    with pytest.raises(ValueError, match=key):
        optimizer.load_state_dict(saved, allow_muon_precision_change=warm_start)
    assert not optimizer.state


@pytest.mark.parametrize("index,shape", [(-1, (3, 2)), (-3, (4,)), (-3, (0, 2))])
def test_muon_layout_rechecked_before_every_update(index, shape):
    optimizer, params = _make_optimizer(rank=0)
    optimizer._validate_step_inputs(1)
    with torch.no_grad():
        params[index].set_(torch.zeros(shape))
    params[index].grad = torch.ones_like(params[index])
    with pytest.raises(ValueError, match="Muon"):
        optimizer.step()
    assert not optimizer.state
    assert optimizer.last_step_stats is None


def test_new_group_rechecks_layout_and_each_step_checks_dynamic_values():
    optimizer, params = _make_optimizer(rank=0)
    optimizer._validate_step_inputs(1)
    optimizer.param_groups[0]["lr"] = float("nan")
    with pytest.raises(ValueError, match="learning rate"):
        optimizer._validate_step_inputs(1)
    optimizer.param_groups[0]["lr"] = 0.01
    params[0].grad = None
    with pytest.raises(ValueError, match="missing"):
        optimizer._validate_step_inputs(1)
    params[0].grad = torch.zeros_like(params[0])
    bad = torch.nn.Parameter(torch.zeros(3))
    bad.grad = torch.ones_like(bad)
    optimizer.add_param_group(dict(kind="muon", params=[bad], lr=0.01, weight_decay=0.))
    with pytest.raises(ValueError, match="matrices"):
        optimizer._validate_step_inputs(1)
