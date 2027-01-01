"""Compare native EP and independent eager routing from a common global checkpoint."""

from datetime import timedelta
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat import checkpoint_manager as checkpoints
from nanochat.gpt import GPT, GPTConfig, MLP
from nanochat.model_config import bind_model_config
from nanochat.training_config import base_batch_lr_scale
from nanochat.training_routes.experts import SparseExperts, finish_routing
from nanochat.training_routes.parallel import checkpoint_weights, partition_experts
from tokenizer_test_helpers import make_tokenizer


def independent_route(layer, inputs, report=False):
    flat = inputs.reshape(-1, inputs.size(-1))
    logits = torch.nn.functional.linear(flat.float(), layer.router.weight)
    probability = logits.softmax(-1)
    scores = probability + layer.route_bias if layer.bias_rate else logits
    selected = scores.topk(layer.k, dim=-1).indices
    coefficients = (probability.gather(-1, selected) if layer.k == 1
                    else logits.gather(-1, selected).softmax(-1))
    low = layer.down(flat)
    mixed = torch.zeros_like(low)
    for expert_id, expert in enumerate(layer.experts):
        rows, slots = torch.where(selected == expert_id)
        contribution = expert(low[rows]) * coefficients[rows, slots, None]
        mixed = mixed.index_add(0, rows, contribution)
    result = layer.up(mixed)
    if layer.shared is not None:
        shared = layer.shared(flat)
        if layer.shared_gate is not None:
            shared = shared * layer.shared_gate(flat).sigmoid()
        result = result + shared
    output = result.reshape_as(inputs)
    if report or layer.bias_rate and torch.is_grad_enabled():
        counts = torch.bincount(selected.flatten(), minlength=layer.total_experts)
        if layer.bias_rate and torch.is_grad_enabled():
            layer.reference_counts += counts
        if report:
            load = counts / selected.numel()
            balance = layer.total_experts * (load * probability.mean(0)).sum()
            z_loss = logits.double().logsumexp(-1).square().mean()
            return output, balance, z_loss
    return output


def load_model(directory, group=None):
    weights, _, meta = checkpoints.load_checkpoint(directory, 0, "cpu")
    config = checkpoints.model_config_from_checkpoint(meta)
    with torch.device("meta"):
        model = GPT(config)
    if group is not None:
        partition_experts(model, weights, group)
    model.load_state_dict(weights, strict=True, assign=True)
    model.init_rotary_embeddings()
    model.configure_attention_backend("cpu", "sdpa")
    return model


def initialize_checkpoint(directory, *, top_k, latent, shared, dense, bias):
    tokenizer = make_tokenizer(merges=False)
    config = GPTConfig(n_layer=2, n_embd=32, n_head=2, n_kv_head=2, sequence_len=8,
                       vocab_size=tokenizer.get_vocab_size(), experts=4, expert_top_k=top_k,
                       smear=True, backout=True, residual_lambda=True,
                       shared_expert=shared, expert_latent_dim=latent, first_dense_layers=dense,
                       expert_hidden_dim=24, shared_expert_hidden_dim=48 if shared else None,
                       ffn_hidden_dim=48, compute_dtype="float32", router_bias_rate=bias)
    torch.manual_seed(41)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, MLP):
                module.c_proj.weight.normal_(std=.03)
            if isinstance(module, SparseExperts) and bias:
                # Select only a subset of the global experts regardless of input.
                module.route_bias.copy_(torch.tensor([.9, .8, -.8, -.9]))
    checkpoints.save_checkpoint(directory, 0, model.state_dict(), None, bind_model_config(config),
                                tokenizer=tokenizer)


def compare(actual, expected, metrics, name):
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5, msg=lambda msg: f"{name}: {msg}")
    error = (actual.detach().double() - expected.detach().double()).abs()
    absolute = error.max().item() if error.numel() else 0.0
    relative = error.norm().item() / max(expected.detach().double().norm().item(), 1e-12)
    group = metrics.setdefault(name, {"max_abs": 0., "max_relative_l2": 0.})
    group["max_abs"] = max(group["max_abs"], absolute)
    group["max_relative_l2"] = max(group["max_relative_l2"], relative)


def batch(rank):
    length = 3 + rank
    tokens = (torch.arange(length) + 5 * rank + 2)[None, :]
    targets = tokens.roll(-1, -1)
    if rank % 2 == 0:
        targets[:, -1] = -1
    return tokens, targets


def global_name(key, offset):
    if ".mlp.experts." not in key:
        return key
    stem, tail = key.split(".experts.")
    ordinal, suffix = tail.split(".", 1)
    return f"{stem}.experts.{offset + int(ordinal)}.{suffix}"


def worker(rank, world, root, balance):
    root = Path(root)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    try:
        model = load_model(root, SimpleNamespace(rank=rank, size=world))
        reference = load_model(root)
        independent_layers = [layer for layer in reference.modules() if isinstance(layer, SparseExperts)]
        for layer in independent_layers:
            layer.forward = MethodType(independent_route, layer)
            layer.reference_counts = torch.zeros(layer.total_experts, dtype=torch.long)

        metrics = {}
        x, y = batch(rank)
        with torch.no_grad():
            compare(model(x), reference(x), metrics, "logits")

        real_input, ref_input = [], []
        def retain(layer_inputs, recorded):
            layer_inputs[0].retain_grad()
            recorded.append(layer_inputs[0])
        first_routed = model.transformer.h[model.config.first_dense_layers].mlp
        hooks = (first_routed.register_forward_pre_hook(lambda _, a: retain(a, real_input)),
                 independent_layers[0].register_forward_pre_hook(lambda _, a: retain(a, ref_input)))
        options = dict(return_loss_components=True, router_balance=balance, router_z_loss=.001)
        try:
            actual_loss, actual_details = model(x, y, loss_reduction="sum", **options)
            batches = [batch(peer) for peer in range(world)]
            reference_results = [reference(*args, loss_reduction="sum", **options) for args in batches]
        finally:
            for hook in hooks:
                hook.remove()
        expected_loss, expected_details = reference_results[rank]
        compare(actual_loss, expected_loss, metrics, "objective")
        compare(actual_details, expected_details, metrics, "ce_and_aux_sums")
        total_targets = sum(int(labels.ne(-1).sum()) for _, labels in batches)
        # Reverse All-to-All sums expert contributions from all ranks. BASE
        # averages both these sums and the replicated parameter gradients.
        (actual_loss * world / total_targets).backward()
        (sum(value for value, _ in reference_results) / total_targets).backward()
        compare(real_input[0].grad / world, ref_input[rank].grad, metrics, "router_input_gradient")
        expected_params = dict(reference.named_parameters())
        offset = first_routed.expert_start
        for key, param in model.named_parameters():
            grad = param.grad.detach().clone()
            expected = expected_params[global_name(key, offset)].grad
            if ".mlp.experts." in key:
                name = "expert_gradient"
            else:
                dist.all_reduce(grad)
                name = ("router_gradient" if ".router." in key else
                        "shared_gradient" if ".shared." in key else
                        "latent_projection_gradient" if ".mlp.down." in key or ".mlp.up." in key else
                        "dense_gradient")
            compare(grad / world, expected, metrics, name)

        lr_scale = base_batch_lr_scale(sum(tokens.numel() for tokens, _ in batches))
        rates = dict(matrix_lr=.02 * lr_scale, unembedding_lr=.008 * lr_scale,
                     embedding_lr=.3 * lr_scale, scalar_lr=.5 * lr_scale)
        optimizer, reference_optimizer = model.setup_optimizer(**rates), reference.setup_optimizer(**rates)
        reference_optimizer.distributed = False
        optimizer.set_gradient_policy(.5)
        reference_optimizer.set_gradient_policy(.5)
        optimizer.step()
        reference_optimizer.step()
        torch.testing.assert_close(torch.tensor(optimizer.last_step_stats["global_grad_norm"]),
                                   torch.tensor(reference_optimizer.last_step_stats["global_grad_norm"]),
                                   atol=1e-6, rtol=1e-5)
        metrics["norm"] = {"actual": optimizer.last_step_stats["global_grad_norm"],
                           "reference": reference_optimizer.last_step_stats["global_grad_norm"]}
        routing = finish_routing(model, report=True)
        with torch.no_grad():
            for layer in independent_layers:
                if layer.bias_rate:
                    counts = layer.reference_counts.float()
                    sign = (counts.mean() - counts).sign()
                    layer.route_bias.add_((sign - sign.mean()) * layer.bias_rate).clamp_(-1., 1.)
        full = checkpoint_weights(model)
        if rank == 0:
            expected = reference.state_dict()
            assert full.keys() == expected.keys()
            for key in full:
                compare(full[key], expected[key], metrics, "reconstructed_weights_and_bias")

        # A rank can enter the routed layer with no local tokens, even
        # though the full attention model requires nonempty batches.
        length = 0 if rank == 0 else rank + 1
        empty_probe = torch.ones(1, length, model.config.n_embd, requires_grad=True)
        real = first_routed(empty_probe)
        ideal = independent_layers[0](empty_probe.detach())
        if length:
            compare(real, ideal, metrics, "empty_rank_peer_output")
        else:
            assert real.shape == empty_probe.shape
        real.sum().backward()
        assert empty_probe.grad is not None and torch.isfinite(empty_probe.grad).all()
        finish_routing(model, discard=True)
        (root / f"metrics-rank{rank}.json").write_text(
            json.dumps(dict(metrics=metrics, routes=routing, valid_targets=total_targets), indent=2),
            encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("world,top_k,latent,shared,dense,bias,balance", [
    (2, 1, None, False, 0, 0., .01),
    (2, 2, 16, True, 1, .01, 0.),
    (2, 2, None, True, 0, 0., .01),
    (4, 2, 8, True, 0, .01, 0.),
])
def test_gloo_ep_matches_independent_full_model(tmp_path, world, top_k, latent, shared, dense, bias, balance):
    initialize_checkpoint(tmp_path, top_k=top_k, latent=latent, shared=shared, dense=dense, bias=bias)
    mp.spawn(worker, args=(world, str(tmp_path), balance), nprocs=world, join=True)
    results = [json.loads((tmp_path / f"metrics-rank{rank}.json").read_text()) for rank in range(world)]
    if bias:
        assert all(values["unused"] >= 2 for values in results[0]["routes"].values())
