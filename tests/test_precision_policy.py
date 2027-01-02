"""Device-bound precision and backend selection."""

from copy import deepcopy
import sys

import pytest
import torch

from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.fp8 import Float8Linear, preflight_float8_training
from nanochat.gpt import GPT, GPTConfig
from scripts.training_cli import base_parser, sft_parser
from scripts.stage_train import stage_parser
from nanochat.training_routes.stage_options import parse_routes


def tiny_model(dtype="float32"):
    model = GPT(GPTConfig(
        sequence_len=8, vocab_size=32, n_layer=2, n_head=1,
        n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype=dtype,
    ))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    return model


def test_cpu_auto_policy_ignores_cuda_availability(monkeypatch):
    monkeypatch.setenv("NANOCHAT_DTYPE", "float32")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    policy = resolve_precision_policy("cpu")
    assert policy.dtype == torch.float32
    assert policy.as_dict()["compute_dtype"] == "float32"
    assert policy.tf32_enabled is False


@pytest.mark.parametrize("mode", ("rlvr", "dpo", "cpt", "distill"))
@pytest.mark.parametrize("requested", (None, "auto", "bfloat16", "float32"))
def test_generic_stage_precision_argument(monkeypatch, mode, requested):
    argv = ["stage_train", "--source-dir", "source", "--source-step", "0",
            "--output-dir", "output", "--train", "train.jsonl",
            "--validation", "valid.jsonl", "--steps", "1"]
    if requested is not None:
        argv += ["--compute-dtype", requested]
    monkeypatch.setattr(sys, "argv", argv)
    args = parse_routes(stage_parser(mode), mode)
    assert args.compute_dtype == requested


@pytest.mark.parametrize(("capability", "expected"), [((8, 9), torch.bfloat16),
                                                        ((7, 5), torch.float32)])
def test_generic_stage_auto_precision_on_cuda(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    assert resolve_precision_policy("cuda:0", "auto").dtype == expected
    assert resolve_precision_policy("cuda:0", "float32").dtype == torch.float32
    if expected == torch.bfloat16:
        assert resolve_precision_policy("cuda:0", "bfloat16").dtype == torch.bfloat16


def test_removed_float16_precision_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="Unknown compute dtype"):
        resolve_precision_policy("cpu", requested="float16")
    monkeypatch.setenv("NANOCHAT_DTYPE", "float16")
    with pytest.raises(ValueError, match="Unknown compute dtype"):
        resolve_precision_policy("cpu")
    monkeypatch.delenv("NANOCHAT_DTYPE")
    for parser in (base_parser(), sft_parser()):
        with pytest.raises(SystemExit):
            parser.parse_args(["--compute-dtype=float16"])


def test_strict_fp32_disables_tf32(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    policy = resolve_precision_policy("cuda:0", requested="auto", strict_fp32=True)
    assert policy.dtype_name == "float32" and policy.tf32_enabled is False
    with pytest.raises(ValueError, match="conflicts"):
        resolve_precision_policy("cuda:0", requested="bfloat16", strict_fp32=True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    values = []
    monkeypatch.setattr(torch, "set_float32_matmul_precision", values.append)
    apply_precision_policy(policy)
    assert values == ["highest"]
    assert torch.backends.cudnn.allow_tf32 is False


def test_fp32_and_tf32_are_distinct_cuda_modes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    strict = resolve_precision_policy("cuda:0", "float32")
    accelerated = resolve_precision_policy("cuda:0", "float32", fp32_matmul_mode="tf32")
    assert strict.dtype == accelerated.dtype == torch.float32
    assert strict.fp32_matmul_mode == "strict" and not strict.tf32_enabled
    assert accelerated.fp32_matmul_mode == "tf32" and accelerated.tf32_enabled
    with pytest.raises(ValueError, match="conflicts"):
        resolve_precision_policy("cuda:0", "float32", strict_fp32=True, fp32_matmul_mode="tf32")
    assert base_parser().parse_args(["--compute-dtype=float32", "--fp32-matmul-mode=tf32"]).fp32_matmul_mode == "tf32"
    assert sft_parser().parse_args(["--compute-dtype=float32", "--fp32-matmul-mode=tf32"]).fp32_matmul_mode == "tf32"


def test_unsupported_cuda_bf16_is_rejected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    assert resolve_precision_policy("cuda:0", requested="auto").dtype_name == "float32"
    with pytest.raises(RuntimeError, match="does not support bfloat16"):
        resolve_precision_policy("cuda:0", requested="bfloat16")
    with pytest.raises(RuntimeError, match="TF32 matmul mode requires CUDA SM 8.0"):
        resolve_precision_policy("cuda:0", requested="float32", fp32_matmul_mode="tf32")


def test_explicit_model_dtype_controls_cache_and_muon_policy():
    model = tiny_model("bfloat16")
    assert model.config.compute_dtype == "bfloat16"
    assert model.cos.dtype == torch.bfloat16
    assert model.kv_bytes_per_token() == 2 * 2 * 1 * 32 * 2
    optimizer = model.setup_optimizer()
    assert all(g["use_bf16"] for g in optimizer.param_groups if g["kind"] == "muon")
    state = deepcopy(optimizer.state_dict())
    state["param_groups"][-1]["use_bf16"] = False
    with pytest.raises(ValueError, match="Muon precision policy"):
        optimizer.load_state_dict(state)
    del state["param_groups"][-1]["use_bf16"]
    with pytest.raises(ValueError, match="Muon precision policy"):
        optimizer.load_state_dict(state, allow_muon_precision_change=True)


def test_muon_bf16_momentum_can_warm_start_fp32_without_changing_precision_policy():
    source = tiny_model("bfloat16").setup_optimizer()
    target = tiny_model("float32").setup_optimizer()
    source_group = next(group for group in source.param_groups if group["kind"] == "muon")
    target_group_index = next(index for index, group in enumerate(target.param_groups) if group["kind"] == "muon")
    source_param = source_group["params"][0]
    momentum = torch.ones(len(source_group["params"]), *source_param.shape)
    source.state[source_param]["momentum_buffer"] = momentum
    with pytest.raises(ValueError, match="second_momentum_buffer"):
        target.load_state_dict(source.state_dict(), allow_muon_precision_change=True)
    assert not target.state
    rows, cols = source_param.shape
    second = torch.ones(len(momentum), *((rows, 1) if rows >= cols else (1, cols)))
    source.state[source_param]["second_momentum_buffer"] = second
    target.load_state_dict(source.state_dict(), allow_muon_precision_change=True)
    target_group = target.param_groups[target_group_index]
    assert target_group["use_bf16"] is False
    torch.testing.assert_close(target.state[target_group["params"][0]]["momentum_buffer"], momentum)
    torch.testing.assert_close(target.state[target_group["params"][0]]["second_momentum_buffer"], second)


def test_fp8_preflight_reports_cpu_rejection_and_input_policy():
    layer = Float8Linear.from_float(torch.nn.Linear(16, 16, bias=False))
    with pytest.raises(RuntimeError, match="requires CUDA"):
        preflight_float8_training(layer, "cpu", torch.bfloat16)
    with pytest.raises(TypeError, match="requires bfloat16"):
        layer(torch.randn(16, 16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fp8_preflight_exercises_real_cuda_kernel():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 requires SM 8.9 or newer")
    layer = Float8Linear.from_float(torch.nn.Linear(16, 16, bias=False).cuda())
    for device in ("cuda", "cuda:0"):
        report = preflight_float8_training(layer, device, torch.bfloat16)
        assert report["converted_layers"] == 1
        assert report["checked_shapes"] == [(16, 16)]
        assert report["diagnostics"][""]["forward"]["nonfinite_count"] == 0


def test_backend_selection_without_probe(monkeypatch):
    model = tiny_model()
    monkeypatch.setenv("NANOCHAT_ATTENTION_BACKEND", "fa2")
    assert model.configure_attention_backend("cpu", "sdpa") == "sdpa"
    with pytest.raises(RuntimeError, match="CUDA"):
        model.configure_attention_backend("cpu", "fa2")
