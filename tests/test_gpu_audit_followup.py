import copy
import json

import pytest
import torch


def test_abba_rejects_incomplete_and_numerically_invalid_rows():
    from experiments.performance.report import FailedMeasurement, validate_abba

    rows = [dict(label=label, wall_step_ms=20., tokens_s=204800., peak_allocated_mib=10.,
                 samples_gpu_ms=[1.] * 20, loss_finite=True, gradients_finite=True, parameters_finite=True)
            for label in ("default", "optimized", "optimized", "default") * 3]
    report = dict(config=dict(rounds=3, warmup=5, steps=20), rows=rows)
    assert validate_abba(report)["default"]["tokens_s"] == 204800
    with pytest.raises(ValueError, match="schedule"):
        validate_abba(dict(report, rows=rows[:2]))
    bad = copy.deepcopy(report)
    bad["rows"][1]["gradients_finite"] = False
    with pytest.raises(FailedMeasurement, match="gradients_finite"):
        validate_abba(bad)


def test_finalizer_preserves_input_hashes_and_environment(tmp_path):
    from scripts.finalize_performance_reports import main

    source = tmp_path / "inputs"
    source.mkdir()
    path = source / "precision_performance_report.json"
    payload = dict(gpu="testGPU", environment=dict(git_head="testSHA"), rows=[], warmup=100, steps=200)
    original = json.dumps(payload).encode()
    path.write_bytes(original)
    output = tmp_path / "summary"
    assert main(["--source", str(source), "--output", str(output)]) == 0
    result = json.loads((output / "results.json").read_text())[path.name]
    assert path.read_bytes() == original
    assert result["status"] == "INCOMPLETE"
    assert result["environment"] == payload["environment"]
    assert result["protocol"]["steps"] == 200


@pytest.mark.parametrize("config", [{"attention_variant": "gdn"}, {"dsa_top_k": 8}, {"qsa_budget": 8}])
def test_stage_profile_resolves_auto_against_loaded_architecture(config, monkeypatch):
    from nanochat.gpu_profiles import attention, detect
    from nanochat.model_config import GPTConfig

    monkeypatch.setattr(attention, "find_spec", lambda _: True)
    selected = attention.stage_selector(detect.lookup("4060"), "auto")["attention_selector"]
    assert selected(GPTConfig(**config), torch.bfloat16) == "sdpa"
    assert selected(GPTConfig(), torch.bfloat16) == "fa2"
    assert attention.stage_selector(detect.lookup("4060"), "fa2") == {}


def test_ampere_fp32_reference_uses_sdpa_with_fa2_candidate():
    from scripts.ampere_numeric import reference_backend

    assert reference_backend("float32", "fa2") == "sdpa"
    assert reference_backend("bfloat16", "fa2") == "fa2"


@pytest.mark.parametrize("profile", ["4060", "3090", "a800"])
def test_distributed_runtime_disables_advisory_moe_tuning(profile):
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.gpu_profiles import detect, runtime
    from scripts.training_cli import base_parser

    with torch.device("meta"):
        model = GPT(GPTConfig(n_layer=1, n_head=4, n_kv_head=4, n_embd=128, experts=4, vocab_size=128))
    model.configure_attention_backend("cpu", "sdpa")
    args = base_parser().parse_args(["--fused-ce=off", "--cuda-graph=off"])
    policy = detect.lookup(profile)
    report = runtime.configure(model, args, torch.device("cpu"), True, policy)
    assert report["switches"]["tune_gemm"] == "off" and "tune_gemm" in report["moe_fallbacks"]
    args.tune_gemm = "on"
    with pytest.raises(ValueError, match="tune-gemm"):
        runtime.configure(model, args, torch.device("cpu"), True, policy)


def test_fp8_eval_preserves_bias_sharing_mode_and_exception_restore():
    from nanochat.fp8 import Float8Linear
    from nanochat.gpu_profiles.fp8 import disable_fp8
    from torch.nn import functional as F

    layer = Float8Linear(128, 128, bias=True).eval()
    model = torch.nn.ModuleDict({"first": layer, "second": layer})
    x = torch.randn(2, 128)
    with pytest.raises(RuntimeError, match="test interruption"):
        with disable_fp8(model):
            assert model["first"] is model["second"]
            assert not model["first"].training and model["first"].bias is layer.bias
            torch.testing.assert_close(model["first"](x), F.linear(x, layer.weight, layer.bias))
            raise RuntimeError("test interruption")
    assert model["first"] is model["second"] is layer


def test_fp8_metrics_handle_extreme_and_tiny_inputs():
    from scripts.fp8_numerics import error_stats, judge_case

    stats = error_stats(torch.tensor([2e20]), torch.tensor([1e20]))
    assert stats["rms_relative"] == pytest.approx(1.)
    assert error_stats(torch.tensor([1e-12]), torch.tensor([1e-12]))["cosine"] == pytest.approx(1.)
    zeros = error_stats(torch.zeros(4), torch.zeros(4))
    assert zeros["rms_relative"] == 0 and zeros["cosine"] == 1
    invalid = error_stats(torch.ones(4), torch.zeros(4))
    assert judge_case({"comparisons": {"fp8": {"out": invalid}}}, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_indexed_mqa_masks_invalid_loads_and_gradients():
    from nanochat.attention.sparse_cuda import IndexedMQA

    q = torch.ones(1, 2, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros(1, 2, 64, device="cuda", dtype=q.dtype, requires_grad=True)
    v = torch.ones_like(k, requires_grad=True)
    with torch.no_grad():
        k[:, 1] = float("inf")
        v[:, 1] = float("nan")
    ids = torch.ones(1, 2, 16, dtype=torch.int32, device="cuda")
    ids[0, 0, 0] = 0
    bias = torch.full(ids.shape, float("-inf"), device="cuda", dtype=q.dtype)
    bias[0, 0, 0] = 0
    out = IndexedMQA.apply(q, k, v, ids, bias)
    torch.testing.assert_close(out[0, 0], torch.ones_like(out[0, 0]))
    torch.testing.assert_close(out[0, 1], torch.zeros_like(out[0, 1]))
    out.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))
    assert not k.grad[:, 1].count_nonzero() and not v.grad[:, 1].count_nonzero()
