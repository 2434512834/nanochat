"""Independent Gloo DDP probe. The training launcher intentionally remains single-rank."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from advanced_llm.config import Evaluation, Training, load, validate
from advanced_llm.model import build


CONFIGS = Path(__file__).resolve().parents[1] / "configs/experiments/advanced_llm"


def _recipe(index):
    base = load(CONFIGS / f"A{index}.json")
    e = replace(base.model.experts, capacity_factor=0., balance=0.)
    model = replace(base.model, experts=e, width=32, heads=4, hidden=64, vocab=512, context=96,
                    gdn_chunk=32 if base.model.gdn_chunk else 0)
    return validate(replace(base, model=model, training=Training(precision="float32", micro_batch=1),
                            evaluation=Evaluation(chunk=31)))


def _check_synced(tensor):
    rank_zero = tensor.detach().clone()
    dist.broadcast(rank_zero, src=0)
    assert torch.equal(tensor, rank_zero)


def _flat(params):
    return torch.cat([p.detach().reshape(-1) for p in params])


def _exercise(rank, index):
    recipe = _recipe(index)
    torch.manual_seed(943 + rank)
    net = build(recipe, "cpu")
    ddp = DistributedDataParallel(net)
    _check_synced(_flat(net.parameters()))
    baseline = build(recipe, "cpu")
    baseline.load_state_dict(net.state_dict())
    opts = [torch.optim.SGD(model.parameters(), lr=.03, momentum=.9, foreach=False)
            for model in (net, baseline)]
    world = dist.get_world_size()
    assert world == 2 and dist.get_backend() == "gloo"
    rng = torch.Generator().manual_seed(204)
    previous_params = previous_momentum = None
    for step, left_count in enumerate((9, 0, 0)):
        tokens = torch.randint(0, 512, (world, 49), generator=rng)
        x, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
        y[0, left_count:] = -1
        if step == 2:
            y[1].fill_(-1)
        local_x, local_y = x[rank:rank+1], y[rank:rank+1]
        local_count = local_y.ne(-1).sum()
        count = local_count.clone()
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        assert int(count) == int(y.ne(-1).sum()) == (57, 48, 0)[step]
        before = _flat(net.parameters())
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        if not int(count):
            # All ranks skip together, including optimizer momentum and weight decay.
            assert all(p.grad is None for p in net.parameters())
            assert torch.equal(before, previous_params)
            assert torch.equal(previous_momentum, _flat(s["momentum_buffer"] for s in opts[0].state.values()))
            _check_synced(before)
            continue
        with torch.no_grad():
            logits = ddp(local_x)
            target_logits = baseline(x)[rank:rank+1]
            torch.testing.assert_close(logits, target_logits, atol=2e-6, rtol=2e-5)
            logits_err = float((logits-target_logits).abs().max())
        local_sum = ddp(local_x, local_y, loss_reduction="sum")
        if not local_y.ne(-1).any():
            assert local_sum.requires_grad and local_sum.item() == 0.
        total = local_sum.detach().double()
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        wrong_mean = local_sum.detach().double() / local_count.clamp_min(1) / world
        dist.all_reduce(wrong_mean)
        assert abs(wrong_mean - total / count) > 1e-6
        ref_loss = baseline(x, y, loss_reduction="mean")
        torch.testing.assert_close(total / count, ref_loss.detach().double(), atol=2e-6, rtol=1e-6)
        # DDP divides gradients by world size. Undo this before the global token normalization.
        (local_sum * world / count).backward()
        ref_loss.backward()
        grads, reference = [], []
        for (name, p), (other, q) in zip(net.named_parameters(), baseline.named_parameters(), strict=True):
            assert name == other and (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                grads.append(p.grad)
                reference.append(q.grad)
        assert len(grads) == len(list(net.parameters()))
        g, expected = _flat(grads), _flat(reference)
        assert torch.isfinite(g).all() and g.norm() > 0
        _check_synced(g)
        torch.testing.assert_close(g, expected, atol=2e-6, rtol=2e-5)
        if step == 1:
            for block in net.transformer.h:
                for key in ("index_q", "qkv", "c_q"):
                    if hasattr(block.attn, key):
                        assert getattr(block.attn, key).weight.grad.abs().max() > 0
                if index == 7:
                    assert block.mlp.router.weight.grad.abs().max() > 0
                    assert all(expert.c_proj.weight.grad.abs().max() > 0 for expert in block.mlp.experts)
        for opt in opts:
            opt.step()
        parameters = _flat(net.parameters())
        ref_params = _flat(baseline.parameters())
        _check_synced(parameters)
        assert torch.isfinite(parameters).all() and not torch.equal(parameters, before)
        torch.testing.assert_close(parameters, ref_params, atol=2e-6, rtol=2e-5)
        buffers = [_flat(s["momentum_buffer"] for s in opt.state.values()) for opt in opts]
        _check_synced(buffers[0])
        torch.testing.assert_close(*buffers, atol=2e-6, rtol=2e-5)
        previous_params, previous_momentum = parameters, buffers[0]
        errors = torch.tensor([logits_err, abs(total/count - ref_loss.item()), (g-expected).abs().max(),
                               (parameters-ref_params).abs().max(), (buffers[0]-buffers[1]).abs().max()],
                              dtype=torch.float64)
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(f"A{index} update={step+1} labels={int(count)} loss={ref_loss.item():.8f} "
                  f"logits_err={errors[0]:.3g} loss_err={errors[1]:.3g} bad_mean_err={abs(wrong_mean-total/count):.3g} "
                  f"grad_norm={g.norm():.7f} grad_err={errors[2]:.3g} "
                  f"delta={(parameters-before).norm():.7f} param_err={errors[3]:.3g} "
                  f"momentum_err={errors[4]:.3g} "
                  f"grad_tensors={len(grads)}/{len(list(net.parameters()))}", flush=True)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        if rank == 0:
            print(f"torch={torch.__version__} cuda_build={torch.version.cuda} backend=gloo", flush=True)
        for index in (1, 3, 7):
            _exercise(rank, index)
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_advanced_global_token_normalization(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    mp.spawn(_worker, nprocs=2, args=((tmp_path / "rendezvous").resolve().as_uri(),), join=True)
