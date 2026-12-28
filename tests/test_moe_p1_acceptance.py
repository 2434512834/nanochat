"""Configuration, router and checkpoint publication regressions for the three P1s."""

from copy import copy

import pytest
import torch

from nanochat import checkpoint_manager as cm
from nanochat.gpt import GPT, MLP
from nanochat.model_config import bind_model_config
from nanochat.training_routes.architecture import resolve_model_type
from nanochat.training_routes.experts import SparseExperts, finish_routing
from scripts.model_scale import estimate, preview_model
from scripts.training_cli import base_parser
from test_checkpoint_manager import make_tokenizer, small_config


@pytest.mark.parametrize("flags, experts, top_k", [
    ([], 0, 1), (["--experts=0"], 0, 1),
    (["--moe"], 8, 2), (["--moe", "--experts=2"], 2, 1),
    (["--moe", "--experts=4", "--expert-top-k=3", "--no-shared-expert"], 4, 3),
])
def test_preview_uses_training_expert_policy(flags, experts, top_k):
    parser = base_parser()
    args = parser.parse_args(["--depth=1", "--aspect-ratio=64", "--head-dim=64",
                              "--attention=mha", "--num-iterations=1", *flags])
    resolved = copy(args)
    resolve_model_type(parser, resolved, experts_supplied=any(x.startswith("--experts=") for x in flags))
    preview = preview_model(args, 128, "float32")
    actual = GPT(preview.config)
    assert preview.config.experts == resolved.experts == experts
    assert preview.config.expert_top_k == resolved.expert_top_k == top_k
    assert preview.config.shared_expert == resolved.shared_expert
    assert estimate(args, 128)["params"] == sum(p.numel() for p in actual.parameters())
    layer = actual.transformer.h[0].mlp
    if experts:
        assert isinstance(layer, SparseExperts) and layer.router.out_features == len(layer.experts) == experts
    else:
        assert type(layer) is MLP and not hasattr(layer, "router") and not hasattr(layer, "experts")


@pytest.mark.parametrize("flags, assignment, match", [
    (["--experts=4"], {}, "requires --moe"),
    ([], {"experts": False}, "must be an integer"),
    (["--moe"], {"experts": 4.5}, "must be an integer"),
    (["--moe", "--experts=1"], {}, "at least two"),
    (["--moe", "--experts=2", "--expert-top-k=2"], {}, "expert_top_k"),
    (["--moe", "--expert-top-k=0"], {}, "expert_top_k"),
    ([], {"shared_expert": "false"}, "Invalid expert types"),
    (["--shared-expert"], {}, "require --moe"),
])
def test_invalid_expert_options_fail_both_entries(flags, assignment, match, capsys):
    parser = base_parser()
    args = parser.parse_args(flags)
    for key, value in assignment.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=match):
        preview_model(args, 128, "float32")
    with pytest.raises(SystemExit):
        resolve_model_type(parser, args, experts_supplied=True)
    assert match in capsys.readouterr().err


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_router_extreme_and_ordinary_rankings(device, dtype):
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    cfg = small_config(make_tokenizer())
    cfg.experts, cfg.expert_top_k = 3, 2
    layer = SparseExperts(cfg, MLP)
    logits = torch.tensor([[1000, -1000, 0], [1000, 0, -1000],
                           [10000, 9999, -10000], [-1000, -1001, -1002],
                           [.003, .002, .001]], device=device, dtype=dtype)
    probs, routes = layer.select(logits)
    torch.testing.assert_close(probs, logits.float().softmax(-1), atol=0, rtol=0)
    assert torch.equal(routes, logits.float().topk(2).indices)
    assert probs[0, 1:].count_nonzero() == 0
    assert routes[0].tolist() == [0, 2]
    assert torch.equal(routes[-1], probs[-1].topk(2).indices)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_logits_are_rejected(bad):
    cfg = small_config(make_tokenizer())
    cfg.experts = 3
    layer = SparseExperts(cfg, MLP)
    with pytest.raises(RuntimeError, match="MoE router logits must be finite"):
        layer.select(torch.tensor([[1., bad, 0.]]))


@pytest.mark.parametrize("top_k,bias_rate", [(1, 0.), (2, 0.), (1, .1), (2, .1)])
def test_router_weights_and_gradients_match_reference(top_k, bias_rate):
    cfg = small_config(make_tokenizer())
    cfg.experts, cfg.expert_top_k, cfg.router_bias_rate, cfg.shared_expert = 3, top_k, bias_rate, True
    layer = SparseExperts(cfg, MLP)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([1000., -1000., 0.])
        if bias_rate:
            layer.route_bias[0] = -.75
            layer.route_bias[1] = .5
    x = torch.zeros(1, 2, cfg.n_embd, requires_grad=True)
    with torch.no_grad():
        x[0, :, 0] = torch.tensor([1., .001])
        x[0, :, 1] = 1.
    flat = x.flatten(0, -2)
    logits = layer.router(flat)
    probabilities = logits.softmax(-1)
    if bias_rate:
        indices = (probabilities + layer.route_bias).topk(top_k).indices
    else:
        indices = logits.topk(top_k).indices
    selected = probabilities.gather(-1, indices) if top_k == 1 else logits.gather(-1, indices).softmax(-1)
    all_outputs = torch.stack([expert(flat) for expert in layer.experts], dim=1)
    gather = indices[:, :, None].expand(-1, -1, cfg.n_embd)
    expected = layer.shared(flat) + (all_outputs.gather(1, gather) * selected[:, :, None]).sum(1)
    actual, balance, z = layer(x, report=True)
    torch.testing.assert_close(actual.flatten(0, -2), expected)
    assert torch.isfinite(balance) and torch.isfinite(z)
    inputs = (x, *layer.parameters())
    ref_grad = torch.autograd.grad(expected.square().sum(), inputs)
    gradients = torch.autograd.grad(actual.square().sum(), inputs)
    for a, b in zip(gradients, ref_grad, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b)
    assert gradients[1].abs().sum() > 0
    if bias_rate:
        before = layer.route_bias.clone()
        counts = torch.bincount(indices.flatten(), minlength=3)
        assert torch.equal(layer.pending_counts, counts)
        assert layer.route_bias.grad is None
        direction = (counts.float().mean() - counts).sign()
        finish_routing(layer)
        torch.testing.assert_close(layer.route_bias, before + bias_rate * (direction - direction.mean()))


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_checkpoint_model_layout_round_trip(tmp_path, kind):
    tok = make_tokenizer()
    config = small_config(tok)
    config.compute_dtype = "float32"
    if kind == "moe":
        config.experts, config.expert_top_k, config.shared_expert = 4, 2, True
    model = GPT(config)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    cm.save_checkpoint(tmp_path, 1, model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    restored, _, meta = cm.build_model(tmp_path, 1, torch.device("cpu"), "eval", attention_backend="sdpa")
    model.eval()
    tokens = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        assert torch.equal(model(tokens), restored(tokens))
    assert restored.config.expert_top_k == config.expert_top_k
    assert meta["checkpoint_format_version"] == 2


@pytest.mark.parametrize("damage", [
    "dense_as_moe", "moe_as_dense", "router", "expert", "count",
    "shared", "shape", "invalid_top_k", "different_top_k", "local_shard",
])
def test_cannot_publish_inconsistent_moe_checkpoint(tmp_path, damage):
    tok = make_tokenizer()
    dense, moe = small_config(tok), small_config(tok)
    moe.experts, moe.expert_top_k, moe.shared_expert = 4, 2, True
    weights = GPT(dense if damage == "dense_as_moe" else moe).state_dict()
    cfg = dense if damage == "moe_as_dense" else copy(moe)
    stem = "transformer.h.0.mlp."
    if damage == "router":
        del weights[stem + "router.weight"]
    elif damage == "expert":
        del weights[stem + "experts.0.c_fc.weight"]
    elif damage == "count":
        cfg.experts = 3
    elif damage == "shared":
        cfg.shared_expert = False
    elif damage == "shape":
        weights[stem + "router.weight"] = weights[stem + "router.weight"][:, :-1]
    elif damage == "invalid_top_k":
        cfg.expert_top_k = cfg.experts
    elif damage == "different_top_k":
        cfg.expert_top_k = 1
    elif damage == "local_shard":
        weights = {key: value for key, value in weights.items()
                   if not key.startswith((stem + "experts.2.", stem + "experts.3."))}
    with pytest.raises(cm.CheckpointError, match="model state|expert_top_k"):
        cm.save_checkpoint(tmp_path, 1, weights, None, {"model_config": vars(cfg)}, tokenizer=tok)
    assert not list(tmp_path.glob("meta_*.json"))
    assert not list(tmp_path.glob("*.pt"))
