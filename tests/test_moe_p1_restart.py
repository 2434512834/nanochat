"""Process-restart MoE exercise using the production partition and checkpoint APIs."""
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat import checkpoint_manager as cm
from nanochat.gpt import GPT
from nanochat.model_config import bind_model_config
from nanochat.training_routes.experts import finish_routing
from nanochat.training_routes.parallel import StageGroup, checkpoint_weights, partition_experts
from test_base_four_step_resume import _exact
from test_checkpoint_manager import make_tokenizer, small_config


def _worker(rank, root, device_type, world, start, stop):
    root = Path(root)
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if device_type == "cuda" else torch.device("cpu")
    if device_type == "cuda":
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
    if world > 1:
        dist.init_process_group("nccl" if device_type == "cuda" else "gloo",
                                init_method=(root / f"rendezvous-{start}").as_uri(),
                                rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        group = object.__new__(StageGroup)
        group.rank, group.size, group.device = rank, world, device
        tok = make_tokenizer()
        cfg = small_config(tok)
        cfg.experts, cfg.expert_top_k, cfg.shared_expert, cfg.router_bias_rate = 4, 2, True, .01
        cfg.compute_dtype = "float32"
        torch.manual_seed(2027)
        model = GPT(cfg).to(device)
        model.init_weights()
        model.configure_attention_backend(device, "sdpa")
        state = model.state_dict()
        if start:
            state, _, _ = cm.load_checkpoint(root, start, device)
        if world > 1:
            partition_experts(model, state, group)
        model.load_state_dict(state)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        torch.manual_seed(7000 + rank)
        if start:
            shard = cm.load_optimizer_checkpoint(root, start, device, rank=rank)
            optimizer.load_state_dict(shard["optimizer"])
            torch.set_rng_state(shard["cpu_rng"].cpu())
            if device_type == "cuda":
                torch.cuda.set_rng_state(shard["cuda_rng"].cpu(), device)
        traces = []
        layer = model.transformer.h[0].mlp
        for step in range(start + 1, stop + 1):
            # Each rank has a different number of tokens and its own RNG stream.
            tokens = torch.randint(1, tok.get_vocab_size(), (1, 3 + 3 * rank), device=device)
            optimizer.zero_grad(set_to_none=True)
            routes = []
            def capture_routes(_module, _args, logits):
                with torch.no_grad():
                    routes.append(layer.select(logits)[1].cpu().clone())
            with layer.router.register_forward_hook(capture_routes):
                loss = model(tokens, tokens)
            loss.backward()
            if world > 1:
                group.sync_gradients(model)
            optimizer.step()
            finish_routing(model)
            traces.append({"step": step, "tokens": tokens.cpu(), "routes": routes,
                           "loss": loss.item(), "bias": layer.route_bias.cpu().clone(),
                           "rng_draw": torch.rand(()).item()})
        torch.save(traces, root / f"trace-{start}-{rank}.pt")
        weights = checkpoint_weights(model)
        state = {"optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state()}
        if device_type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(device)
        cm.save_checkpoint(root, stop, weights, state, bind_model_config(cfg), rank=rank, tokenizer=tok)
    finally:
        if world > 1:
            dist.destroy_process_group()


@pytest.mark.parametrize("device,world", [
    ("cpu", 2),
    pytest.param("cuda", 1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("cuda", 2, marks=pytest.mark.skipif(torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
                                                  reason="requires two CUDA GPUs and NCCL")),
])
def test_moe_process_restart(tmp_path, monkeypatch, device, world):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    for directory in (full, resumed):
        directory.mkdir()
    for directory, start, stop in [(full, 0, 4), (resumed, 0, 2), (resumed, 2, 4)]:
        mp.spawn(_worker, args=(str(directory), device, world, start, stop), nprocs=world, join=True)
    full_weights, _, meta = cm.load_checkpoint(full, 4, "cpu")
    resumed_weights, _, restored_meta = cm.load_checkpoint(resumed, 4, "cpu")
    assert meta["model_config_sha256"] == restored_meta["model_config_sha256"]
    _exact(full_weights, resumed_weights)
    keys = full_weights.keys()
    assert all(any(term in key for key in keys) for term in
               (".router.weight", ".experts.0.", ".experts.3.", ".shared.", ".route_bias"))
    for rank in range(world):
        full_state = cm.load_optimizer_checkpoint(full, 4, "cpu", rank=rank)
        resumed_state = cm.load_optimizer_checkpoint(resumed, 4, "cpu", rank=rank)
        _exact(full_state, resumed_state)
        trace = torch.load(full / f"trace-0-{rank}.pt", weights_only=True)
        first = torch.load(resumed / f"trace-0-{rank}.pt", weights_only=True)
        last = torch.load(resumed / f"trace-2-{rank}.pt", weights_only=True)
        _exact(trace, first + last)

    if world > 1:
        (resumed / "optim_000004_rank1.pt").unlink()
        with pytest.raises(cm.CheckpointError, match="optim_000004_rank1"):
            cm.load_checkpoint(resumed, 4, "cpu", load_optimizer=True, rank=0)
        # The intact model remains usable for model-only reads.
        _exact(full_weights, cm.load_checkpoint(resumed, 4, "cpu")[0])
