from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from torch import multiprocessing as mp

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config, parse_model_config
from nanochat.training_routes.experts import SparseExperts, finish_routing
from nanochat.training_routes.parallel import StageGroup, checkpoint_weights, partition_experts, clip_expert_gradients


def config(**kwargs):
    base = GPTConfig(sequence_len=16, n_layer=3, n_embd=32, n_head=4, n_kv_head=2, vocab_size=64,
                     compute_dtype="float32", experts=4, expert_top_k=2, first_dense_layers=1,
                     expert_hidden_dim=24, expert_latent_dim=16, shared_expert=True)
    return replace(base, **kwargs)


def make(cfg):
    torch.manual_seed(218)
    model = GPT(cfg)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    for name, p in model.named_parameters():
        if name.endswith("c_proj.weight"):
            torch.nn.init.normal_(p, std=.08)
    return model


@pytest.mark.parametrize("mode", ["standard", "attention", "attention-gated", "learned", "streams"])
def test_mixed_model(mode):
    cfg = config(residual_mode=mode)
    m = make(cfg)
    assert parse_model_config(bind_model_config(cfg), require_digest=True) == cfg
    assert not isinstance(m.transformer.h[0].mlp, SparseExperts)
    assert m.transformer.h[1].mlp.experts[0].c_fc.weight.shape == (24,16)
    assert m.transformer.h[1].mlp.shared.c_fc.weight.shape == (128,32)
    m.num_scaling_params()
    m.estimate_flops()
    opt = m.setup_optimizer()
    x = torch.randint(64, (2,12))
    loss = m(x, targets=x, loss_reduction="sum", router_balance=.02, router_z_loss=.01)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters() if p.requires_grad)
    opt.step()
    m.eval()
    with torch.no_grad():
        cache = KVCache(2, 2, 12, 8, 3, "cpu", torch.float32)
        y = torch.cat([m(part, kv_cache=cache) for part in x.split([3, 8, 1], dim=1)], 1)
        torch.testing.assert_close(y, m(x), atol=2e-6, rtol=1e-4)


def test_selection_bias():
    m = make(config(router_bias_rate=.05))
    layer = m.transformer.h[1].mlp
    with torch.no_grad():
        layer.router.weight.zero_()
    x = torch.randint(64, (2,12))
    for _ in range(2):
        m(x, targets=x).backward()
    counts = layer.pending_counts.clone()
    assert counts.sum() == 96
    assert not layer.route_bias.any()
    finish_routing(m)
    assert (layer.route_bias[counts == 0] > 0).all()
    assert (layer.route_bias[counts > 0] < 0).all()
    assert layer.pending_counts is None
    with pytest.raises(ValueError, match="balance"):
        m(x, targets=x, loss_reduction="sum", router_balance=.1)


def worker(rank, path, native=False):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        group = object.__new__(StageGroup)
        group.size, group.rank = 2, rank
        group.device = torch.device("cpu")
        cfg = config(residual_mode="learned", expert_top_k=1)
        dense, shard = make(cfg), make(cfg)
        # Deliberately give rank 0 no routed tokens.
        with torch.no_grad():
            for layer in dense.transformer.h[1:]:
                layer.mlp.router.weight.zero_()
        state = {k:v.clone() for k,v in dense.state_dict().items()}
        partition_experts(shard, state, group)
        shard.load_state_dict(state)
        xs = [torch.randint(64,(1,n)) for n in (5,9)]
        if native:
            opt = shard.setup_optimizer()
            opt.set_gradient_policy(.1)
            assert any(g.get("expert_local") for g in opt.param_groups)
            x = xs[rank]
            (shard(x, targets=x, loss_reduction="sum") / 7).backward()
            opt.step()
            restored = shard.setup_optimizer()
            restored.load_state_dict(opt.state_dict())
            merged = checkpoint_weights(shard)
            if rank == 0:
                dense.load_state_dict(merged)
                torch.save(merged, path+".weights")
            return
        dense_opt = torch.optim.AdamW(dense.parameters(), lr=.001)
        for x in xs:
            (dense(x, targets=x, loss_reduction="sum") / 14).backward()
        expected_norm = torch.nn.utils.clip_grad_norm_(dense.parameters(), .01)
        dense_opt.step()

        shard_opt = torch.optim.AdamW(shard.parameters(), lr=.001)
        x = xs[rank]
        (shard(x, targets=x, loss_reduction="sum") / 14).backward()
        group.sync_gradients(shard)
        norm = clip_expert_gradients(shard, .01)
        torch.testing.assert_close(norm, expected_norm)
        shard_opt.step()
        merged = checkpoint_weights(shard)
        if rank == 0:
            torch.testing.assert_close(merged, dense.state_dict(), atol=2e-6, rtol=2e-4)
    finally:
        dist.destroy_process_group()


def test_native_muon_equivalence(tmp_path):
    path = str(tmp_path/"native")
    mp.start_processes(worker, args=(path, True), nprocs=2, start_method="spawn")
    cfg = config(residual_mode="learned", expert_top_k=1)
    dense = make(cfg)
    make(cfg)
    with torch.no_grad():
        for layer in dense.transformer.h[1:]:
            layer.mlp.router.weight.zero_()
    opt = dense.setup_optimizer()
    opt.set_gradient_policy(.1)
    for n in (5,9):
        x = torch.randint(64,(1,n))
        (dense(x, targets=x, loss_reduction="sum") / 14).backward()
    opt.step()
    torch.testing.assert_close(torch.load(path+".weights", weights_only=True), dense.state_dict(),
                               atol=2e-5, rtol=2e-4)


def test_partition_equivalence(tmp_path):
    mp.start_processes(worker, args=(str(tmp_path/"rendezvous"),), nprocs=2, start_method="spawn")


@pytest.mark.parametrize("attention",["dsa","csa2"])
def test_combined_gated_moe(attention):
    options = (dict(dsa_top_k=3,dsa_score_gap=4.) if attention == "dsa"
               else dict(attention_variant="csa2",sparse_budget=2,csa_learned_pool=True))
    model = make(config(n_kv_head=4,residual_mode="attention-gated",**options))
    ids = torch.randint(64,(2,16))
    loss = model(ids,targets=ids)
    loss.backward()
    for block in model.transformer.h:
        assert block.mixer.write_gate.grad is not None
        assert block.mixer.write_gate.grad.isfinite().all()
    model.eval()
    with torch.no_grad():
        cache = KVCache(2,4,16,8,3,"cpu",torch.float32)
        generated = torch.cat([model(chunk,kv_cache=cache) for chunk in ids.split([8,5,3],1)],1)
        torch.testing.assert_close(generated,model(ids),atol=2e-6,rtol=1e-4)
