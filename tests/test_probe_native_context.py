import json
import sys

import pytest
import torch

from scripts.probe_native_context import (
    NativeCheckError,
    _last_attention,
    _verify_adamw_step,
    main,
    probe,
)


def test_cpu_context_update():
    row = probe(24, "cpu")
    assert row["supervised_tokens"] == row["length"] == 24
    assert row["grad_norm"] > 0 and row["lm_head_delta"] > 0
    assert row["backend"] == "sdpa" and row["model_config_sha256"]
    assert "post_update" not in row and "adamw" not in row


@pytest.mark.parametrize("value", [1, "yes", None, True])
def test_single_split_needs_explicit_external_cuda(value):
    from nanochat.flash_attention import AttentionBackend
    from nanochat.gpt import GPT, GPTConfig

    with pytest.raises(ValueError, match="Single-split"):
        probe(24, "cpu", fa2_single_split=value)
    with pytest.raises(ValueError, match="Single-split"):
        AttentionBackend("fa2-torch", fa2_single_split=value)
    with torch.device("meta"):
        model = GPT(GPTConfig(sequence_len=24, n_layer=1, n_head=1, n_kv_head=1, n_embd=64))
    with pytest.raises(ValueError, match="Single-split"):
        model.configure_attention_backend("cpu", "sdpa", fa2_single_split=value)
    assert model.attention_backend is None


@pytest.mark.parametrize("enabled", [True, False])
def test_split_choice_only_sent_to_explicit_fa2(enabled):
    from types import ModuleType

    from nanochat.flash_attention import AttentionBackend, flash_attn_with_kvcache

    seen = []
    impl = ModuleType("test_fa2")

    def read(query, keys, values, **kwargs):
        seen.append(kwargs)
        return torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)
        ).transpose(1, 2)

    impl.flash_attn_with_kvcache = read
    backend = AttentionBackend("fa2", impl, fa2_single_split=enabled)
    pos = torch.tensor([2], dtype=torch.int32)
    q = torch.zeros(1, 1, 1, 16)
    cache = torch.arange(32.0).reshape(1, 2, 1, 16)
    out = flash_attn_with_kvcache(q, cache, cache, cache_seqlens=pos, backend=backend)
    torch.testing.assert_close(out, cache.mean(1, keepdim=True))
    assert len(seen) == 1
    if enabled:
        assert seen[0]["num_splits"] == 1
    else:
        assert "num_splits" not in seen[0]


@pytest.mark.parametrize("length", [True, -1, 1, 131072])
def test_reject_unsafe_cpu_length(length):
    with pytest.raises(ValueError):
        probe(length, "cpu")


@pytest.mark.parametrize("length", [2, 24, 1025])
def test_post_update_context_and_adamw(length):
    result = probe(length, "cpu", verify_update=True)
    assert result["status"] == "PASS"
    assert result["post_update"]["kv"] == "PASS"
    assert result["post_update"]["same_token"]
    assert result["post_update"]["kv_max_abs"] <= 1e-5
    assert result["post_update"]["rotary_capacity"] == length
    assert result["adamw"]["state_count"] > 0 and result["adamw"]["step"] == 1
    assert result["muon"]["group_count"] > 0 and result["muon"]["updated_parameters"] > 0
    assert "cuda_update_ms" not in result and "cuda_tokens_per_second" not in result
    calls = result["post_update"]["attention"]["calls"]
    assert calls[0]["q"][2] == length and calls[0]["causal"]
    assert calls[-1]["q"][2] == 1 and calls[-1]["k"][2] == length
    assert not calls[-1]["causal"] and not calls[-1]["explicit_mask"]


def test_fp64_last_query_matches_dense_reference():
    gen = torch.Generator().manual_seed(741)
    q = torch.randn(1, 1, 1, 8, dtype=torch.float64, generator=gen)
    k, v = torch.randn(2, 1, 1, 16387, 8, dtype=torch.float64, generator=gen)
    full = ((q @ k.transpose(-2, -1)) / (8 ** 0.5)).softmax(-1) @ v
    torch.testing.assert_close(_last_attention(q, k, v), full, rtol=1e-12, atol=1e-14)


def test_cli_keeps_failed_update_diagnostics(tmp_path, monkeypatch):
    from scripts.validation import context

    def fail_kv(ctx, model, length, item):
        item.update(phase="kv", kv_max_abs=0.2)
        raise AssertionError("injected KV mismatch")

    monkeypatch.setattr(context, "physical", fail_kv)
    path = tmp_path / "failure.jsonl"
    monkeypatch.setattr(sys, "argv", ["probe", "--device", "cpu", "--verify-update",
                                     "--lengths", "4", "--output", str(path)])
    with pytest.raises(NativeCheckError, match="injected KV mismatch"):
        main()
    record = json.loads(path.read_bytes())
    assert record["status"] == record["post_update"]["kv"] == "FAIL"
    assert record["post_update"]["kv_max_abs"] == 0.2 and record["adamw"]["step"] == 1


@pytest.mark.parametrize("damage", ["state", "step", "exp_avg", "exp_avg_sq", "weight"])
def test_invalid_update_rejected(damage):
    from nanochat.optim import MuonAdamW

    param = torch.nn.Parameter(torch.tensor([0.5, 0.25]))
    before = {param: param.detach().clone()}
    optimizer = MuonAdamW([{"params": [param], "kind": "adamw", "lr": 0.01, "eps": 1e-8,
                            "betas": (0.9, 0.999), "weight_decay": 0.01}])
    param.grad = torch.tensor([0.25, -0.5])
    optimizer.step()
    _verify_adamw_step(optimizer, before)
    if damage == "state":
        optimizer.state.clear()
    elif damage == "step":
        optimizer.state[param]["step"] = True
    elif damage == "weight":
        param.detach().copy_(before[param])
    elif damage == "exp_avg":
        optimizer.state[param][damage].fill_(float("nan"))
    else:
        optimizer.state[param][damage].zero_()
    with pytest.raises((AssertionError, ValueError)):
        _verify_adamw_step(optimizer, before)


def test_verified_cli_keeps_prior_report(tmp_path, monkeypatch):
    path = tmp_path / "result.jsonl"
    monkeypatch.setattr(sys, "argv", ["probe", "--device", "cpu", "--verify-update",
                                     "--lengths", "2", "32", "--output", str(path)])
    main()
    original = path.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    assert [row["length"] for row in rows] == [2, 32]
    assert all(row["post_update"]["kv"] == "PASS" for row in rows)
    with pytest.raises(FileExistsError):
        main()
    assert path.read_bytes() == original
