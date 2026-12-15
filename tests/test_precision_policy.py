"""Device-bound precision and eval weight residency contracts."""

from copy import deepcopy

import pytest
import torch

import nanochat.flash_attention as attention_module
from nanochat.common import apply_precision_policy, resolve_precision_policy
from nanochat.fp8 import Float8Linear, preflight_float8_training
from nanochat.gpt import GPT, GPTConfig, Linear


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


def test_unsupported_cuda_bf16_is_rejected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    assert resolve_precision_policy("cuda:0", requested="auto").dtype_name == "float32"
    with pytest.raises(RuntimeError, match="does not support bfloat16"):
        resolve_precision_policy("cuda:0", requested="bfloat16")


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


def test_muon_bf16_momentum_can_warm_start_fp32_without_changing_precision_policy():
    source = tiny_model("bfloat16").setup_optimizer()
    target = tiny_model("float32").setup_optimizer()
    source_group = next(group for group in source.param_groups if group["kind"] == "muon")
    target_group_index = next(index for index, group in enumerate(target.param_groups) if group["kind"] == "muon")
    source_param = source_group["params"][0]
    momentum = torch.ones(len(source_group["params"]), *source_param.shape)
    source.state[source_param]["momentum_buffer"] = momentum
    target.load_state_dict(source.state_dict(), allow_muon_precision_change=True)
    target_group = target.param_groups[target_group_index]
    assert target_group["use_bf16"] is False
    torch.testing.assert_close(target.state[target_group["params"][0]]["momentum_buffer"], momentum)


def test_eval_linear_residency_preserves_logits_and_sensitive_parameters():
    model = tiny_model("bfloat16")
    inputs = torch.tensor([[1, 2, 3, 4]])
    model.eval()
    with torch.inference_mode():
        before = model(inputs)
    scalars_before = model.resid_lambdas.detach().clone()
    report = model.prepare_inference_weights()
    assert report["parameter_bytes_after"] < report["parameter_bytes_before"]
    assert all(module.weight.dtype == torch.bfloat16 for module in model.modules() if isinstance(module, Linear))
    assert model.resid_lambdas.dtype == torch.float32
    torch.testing.assert_close(model.resid_lambdas, scalars_before, rtol=0, atol=0)
    with torch.inference_mode():
        after = model(inputs)
    assert after.dtype == torch.float32
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert model.prepare_inference_weights()["converted_layers"] == []


def test_eval_weight_conversion_rejects_training_model():
    model = tiny_model("bfloat16")
    with pytest.raises(RuntimeError, match="eval mode"):
        model.prepare_inference_weights()


def test_fp8_preflight_reports_cpu_rejection_and_input_policy():
    layer = Float8Linear.from_float(torch.nn.Linear(16, 16, bias=False))
    with pytest.raises(RuntimeError, match="requires CUDA"):
        preflight_float8_training(layer, "cpu", torch.bfloat16)
    with pytest.raises(TypeError, match="requires bfloat16 or float16"):
        layer(torch.randn(16, 16))


def test_attention_auto_stops_after_kernel_probe_failure(monkeypatch):
    probed = []
    def resolve(device, dtype, head_dim, requested):
        if requested == "fa3":
            raise ImportError("missing FA3")
        if requested == "fa2":
            return attention_module.AttentionBackend("fa2")
        return attention_module.SDPA

    def probe(backend, *args):
        probed.append(backend.name)
        if backend.name == "fa2":
            raise RuntimeError("GQA backward failed")
        return [(8, 0)]

    monkeypatch.setattr(attention_module, "resolve_attention_backend", resolve)
    monkeypatch.setattr(attention_module, "preflight_attention_backend", probe)
    with pytest.raises(RuntimeError, match="fa2 failed probe"):
        attention_module.resolve_preflighted_attention_backend(
            "cuda:0", torch.bfloat16, 32, 2, 1, [(8, 0)], requested="auto",
        )
    assert probed == ["fa2"]  # SDPA requires a fresh worker after a real probe failure.
    with pytest.raises(RuntimeError, match="failed probe"):
        attention_module.resolve_preflighted_attention_backend(
            "cuda:0", torch.bfloat16, 32, 2, 1, [(8, 0)], requested="fa2",
        )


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_sdpa_preflight_exercises_actual_cuda_gqa_and_cache():
    backend, report = attention_module.resolve_preflighted_attention_backend(
        "cuda:0", torch.bfloat16, 32, 2, 1, [(2, 0), (-1, 0)], requested="sdpa",
    )
    assert backend.name == "sdpa"
    assert report["windows"] == [(2, 0), (-1, 0)]
