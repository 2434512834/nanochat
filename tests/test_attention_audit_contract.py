import json
import sys

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from nanochat.flash_attention import flash_attn_func, resolve_attention_backend
from scripts import audit_attention_consistency as consistency
from scripts import audit_attention_math as audit
from scripts import audit_packed_operators as packed_audit


def test_packed_attention_preserves_explicit_math_dispatch(monkeypatch):
    monkeypatch.delenv("NANOCHAT_ATTENTION_BACKEND", raising=False)
    x = torch.rand(1, 8, 2, 16, requires_grad=True)
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    backend = resolve_attention_backend("cpu", x.dtype, x.size(-1), "sdpa-math")
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        flash_attn_func(x, x, x, causal=True, document_ids=docs, backend=backend).sum().backward()
    names = {event.name for event in trace.events()}
    assert audit.SDPA_OPERATORS["MATH"] in names
    assert not any("flash_attention_for_cpu" in name for name in names)


def test_forced_native_fused_backend_bypasses_legacy_bf16_override():
    assert audit.audit_route("sdpa", "MATH") == "sdpa"
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION"):
        assert audit.audit_route("sdpa", name) == "sdpa-auto"


def test_trace_requires_actual_fused_forward_and_backward():
    flash = audit.SDPA_OPERATORS["FLASH_ATTENTION"]
    row = dict(requested="sdpa", forced="FLASH_ATTENTION", packed=False, cuda_events=2,
               ops=[audit.SDPA_OPERATORS["MATH"]])
    with pytest.raises(ValueError, match=r"expected FLASH_ATTENTION, observed \['MATH'\]"):
        audit.verify_trace(row)
    row["ops"] = [flash]
    with pytest.raises(ValueError, match="lacks the FLASH_ATTENTION backward"):
        audit.verify_trace(row)
    row["ops"].append(flash + "_backward")
    audit.verify_trace(row)
    assert row["observed_training_backends"] == ["FLASH_ATTENTION"]
    row["cuda_events"] = 0
    with pytest.raises(ValueError, match="No CUDA events"):
        audit.verify_trace(row)


def test_numeric_gate_rejects_outliers_and_matching_nonfinite():
    input = torch.tensor([0.0, 4.0, float("inf")])
    other = torch.tensor([0.0, 4.15, float("inf")])
    result = audit.numeric_check("logits", other, input)
    assert result["outside"] == 2 and result["nonfinite"] == 1
    with pytest.raises(ValueError, match="Numerical gate failed: logits"):
        audit.verify_numerics({"logits": result})
    good = audit.numeric_check("logits", torch.tensor([4.05]), torch.tensor([4.0]))
    audit.verify_numerics({"logits": good})


def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "injected trace, no CUDA")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_faulted_attention_case_cannot_exit_success(monkeypatch, capsys):
    fake_cuda(monkeypatch)
    monkeypatch.setenv("NANOCHAT_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)

    def probe(requested, forced, packed, fused, row, _):
        if forced == "FLASH_ATTENTION":
            row.update(cuda_events=9, ops=[audit.SDPA_OPERATORS["MATH"]])
            audit.verify_trace(row)
        if packed and fused:
            row["numerical_checks"] = {"logits": audit.numeric_check("logits", torch.tensor([20.0]), torch.tensor([0.0]))}
            audit.verify_numerics(row["numerical_checks"])

    monkeypatch.setattr(audit, "gpu_case", probe)
    assert audit.main() == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    failed = [row for row in rows[1:-1] if row["status"] == "FAIL"]
    assert len(failed) == 2
    assert failed[0]["observed_training_backends"] == ["MATH"]
    assert failed[1]["numerical_checks"]["logits"]["outside"] == 1
    assert rows[-1]["status"] == "FAIL" and rows[-1]["exit_code"] == 1


def test_packed_operator_audit_fails_on_error_and_document_leak(monkeypatch, tmp_path):
    fake_cuda(monkeypatch)
    dest = tmp_path / "packed.jsonl"
    monkeypatch.setattr(sys, "argv", ["audit_packed_operators", "--output", str(dest)])
    clean, wrong = {"outside": 0}, {"outside": 1}
    monkeypatch.setattr(packed_audit, "attention", lambda: iter([
        dict(kind="packed_fa2", out=clean, grad=[clean, clean, wrong], previous_document_gradient=[0, 0.001, 0],
             repeated_dropout=False),
    ]))
    monkeypatch.setattr(packed_audit, "convolution", lambda: iter([
        dict(kind="packed_conv", out=clean, final=clean, grad=[clean] * 4, previous_document_dx=0),
    ]))
    assert packed_audit.main() == 1
    failed, passed, summary = [json.loads(line) for line in dest.read_text().splitlines()]
    assert set(failed["violations"]) == {"gradient_2", "document_isolation", "deterministic_dropout"}
    assert passed["status"] == "PASS"
    assert summary == dict(status="FAIL", cases=2, failed=1, exit_code=1)


def test_trajectory_cli_checks_gradients_even_when_weights_match(monkeypatch, tmp_path):
    fake_cuda(monkeypatch)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    dest = tmp_path / "paired.jsonl"
    monkeypatch.setattr(sys, "argv", ["audit_attention_consistency", "--output", str(dest), "--mode", "trajectory"])
    monkeypatch.setattr(consistency, "run_arm", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(consistency, "paired", lambda *_: {
        1: dict(reference={"finite": True}, candidate={"finite": True}, weights={"p": {"outside": 0}},
                gradients={"p": {"outside": 1}}, states={}, layers={}),
    })
    assert consistency.main() == 1
    rows = [json.loads(line) for line in dest.read_text().splitlines()]
    assert all(row["status"] == "FAIL" and row["violations"] == {"1": ["gradients.p"]} for row in rows[:-1])
    assert rows[-1] == dict(status="FAIL", exit_code=1)
