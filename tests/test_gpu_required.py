from dataclasses import fields, replace
from argparse import Namespace

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import detect, policy, runtime
from nanochat.gpu_profiles.schema import Optimizations
from scripts.training_cli import base_parser


@pytest.mark.parametrize("item", fields(Optimizations), ids=lambda item: item.name)
def test_cli_uses_profile_or_explicit_boolean(item):
    parser = base_parser()
    flag = "--" + item.name.replace("_", "-")
    with pytest.raises(SystemExit):
        parser.parse_args([flag, "auto"])
    for key in detect.MODELS:
        profile = detect.lookup(key)
        _, switches = policy.resolve(parser.parse_args([]), profile, 4)
        disabled = (item.name in {"compile_projection", "compile_rmsnorm"}
                    or key in {"a100", "a800"} and item.name in {"cuda_graph", "fused_ce"})
        assert switches[item.name] == ("off" if disabled else "on")
        _, explicit = policy.resolve(parser.parse_args([flag, "on"]), profile, 4)
        assert explicit[item.name] == "on"
    assert getattr(parser.parse_args([flag, "off"]), item.name) == "off"


def test_profile_can_disable_and_cli_can_override():
    profile = detect.lookup("4060")
    profile = replace(profile, optimizations=replace(profile.optimizations, compile_rmsnorm=False))
    parser = base_parser()
    _, switches = policy.resolve(parser.parse_args([]), profile, 0)
    assert switches["compile_rmsnorm"] == "off"
    assert switches["grouped_gemm"] == switches["moe_fusion"] == switches["tune_gemm"] == "off"
    _, switches = policy.resolve(parser.parse_args(["--compile-rmsnorm=on"]), profile, 4)
    assert switches["compile_rmsnorm"] == "on"
    _, disabled = policy.resolve(parser.parse_args(["--grouped-gemm=off"]), profile, 4)
    assert disabled["grouped_gemm"] == disabled["moe_fusion"] == disabled["tune_gemm"] == "off"
    for flag in ("--moe-fusion=on", "--tune-gemm=on"):
        with pytest.raises(ValueError, match="requires --grouped-gemm"):
            policy.resolve(parser.parse_args(["--grouped-gemm=off", flag]), profile, 4)


def test_shared_sm80_defaults_to_compile_only_switches():
    parser = base_parser()
    for card in ("a100", "a800"):
        _, switches = policy.resolve(parser.parse_args([]), detect.lookup(card), 0)
        assert switches["cuda_graph"] == "off"
        assert switches["compile_projection"] == "off"
        assert switches["compile_rmsnorm"] == "off"


def test_full_model_compile_rejects_local_compile():
    from nanochat.gpu_profiles.execution import configure

    args = Namespace(compile_graph_model=True, compile_projection="on", compile_rmsnorm="off")
    with pytest.raises(ValueError, match="cannot be combined"):
        configure(object(), args, torch.device("cuda"), False)


def test_required_cpu_loss_rejected():
    m = GPT(GPTConfig(n_layer=1, n_embd=64, n_head=1, n_kv_head=1, vocab_size=128))
    args = base_parser().parse_args(["--fused-ce=on"])
    with pytest.raises(ValueError, match="fused-ce=on"):
        runtime.configure(m, args, torch.device("cpu"), False, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_strict_profile_refuses_partial_activation(monkeypatch):
    from nanochat.gpu_profiles import tiles
    from nanochat.gpu_profiles.graph import GraphedTrainStep, _batch_layout

    model = GPT(GPTConfig(sequence_len=64, n_layer=2, n_embd=128, n_head=2, n_kv_head=2,
                          vocab_size=512, experts=4, expert_top_k=2, expert_hidden_dim=128,
                          compute_dtype="bfloat16")).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    args = base_parser().parse_args(["--device-batch-size=2"])
    profile = detect.lookup("4060")
    device = torch.device("cuda")
    for env in ("NANOCHAT_MOE_GROUPED", "NANOCHAT_MOE_FUSED", "NANOCHAT_FUSED_CE", "NANOCHAT_CUDA_GRAPH"):
        monkeypatch.setenv(env, "0")
    monkeypatch.setattr(tiles, "tune", lambda *a: ((64, 64), {"skipped": "probe memory budget"}))
    args.tune_gemm = "on"
    with pytest.raises(ValueError, match="probe memory budget"):
        runtime.configure(model, args, device, False, profile)
    args.tune_gemm = "off"
    last = model.transformer.h[-1].mlp
    last.k = 3
    args.moe_fusion = "on"
    with pytest.raises(ValueError, match="moe-fusion=on unavailable.*layer 1"):
        runtime.configure(model, args, device, False, profile)
    args.moe_fusion = None
    report = runtime.configure(model, args, device, False, profile)
    assert report["fused"] == 0 and report["moe_fallbacks"]["moe_fusion"]
    assert not report["fused_ce"] and not model.require_fused_ce
    last.k = 2
    # The explicit CLI request takes precedence over NANOCHAT_FUSED_CE=0.
    args.fused_ce = "on"
    args.cuda_graph = "on"
    report = runtime.configure(model, args, device, False, profile)
    assert model.require_fused_ce
    assert report["grouped"] == report["fused"] == 2 and report["graph"] and report["fused_ce"]
    last.grouped = False
    with pytest.raises(RuntimeError, match="grouped-gemm=on"):
        last(torch.randn(2, 64, 128, dtype=torch.bfloat16, device=device))
    model.fused_softcap_ce = False
    x = torch.zeros((2, 64), device=device, dtype=torch.long)
    with pytest.raises(RuntimeError, match="fused-ce=on"):
        model._training_loss(x, x, "sum")
    graph = GraphedTrainStep(model, {})
    graph.warmups, graph.graph = 3, object()
    graph.x = graph.y = x
    graph.batch_layout = _batch_layout(x, x, None)
    graph.divisor = 128
    with pytest.raises(RuntimeError, match="cannot replay"):
        graph(x, x, 64)
    assert graph.fallbacks == 0
