import json
import sys
from types import SimpleNamespace

import pytest
import torch

from nanochat.qwen_inference import keep_bf16_projection
from nanochat.qwen_runtime import Workers, load_qwen_tokenizer, training_state
from scripts.qwen_grpo import attempt_limits, save_progress


@torch.no_grad()
def test_int8_single_token_projection_dtype(monkeypatch):
    from nanochat.qwen_inference import PackedProjection

    def gemv(x, weight, scale):
        return torch.nn.functional.linear(x.float(), weight.float() * scale.float()[:, None])

    monkeypatch.setattr(torch.ops.aten, "_weight_int8pack_mm", gemv, raising=False)
    layer = torch.nn.Linear(8, 4, dtype=torch.bfloat16)
    layer.weight.fill_(1)
    layer.bias.fill_(0.5)
    projection = PackedProjection(layer, "int8").eval()
    x = torch.ones(1, 2, 8, dtype=torch.bfloat16)
    decoded = projection(x[:, :1])
    assert decoded.dtype == x.dtype
    torch.testing.assert_close(decoded, projection(x)[:, :1], atol=0, rtol=0)
    torch.testing.assert_close(decoded, layer(x[:, :1]), atol=0, rtol=0)


def test_grpo_attempt_budget():
    assert attempt_limits(100, None) == (1200, 2400)
    assert attempt_limits(1, None)[0] >= 100
    assert attempt_limits(100, 2) == (2, 2)


@pytest.mark.parametrize("step", [0, 2])
def test_grpo_preserves_skipped_samples(tmp_path, step):
    workers = Workers(torch.device("cpu"))
    model = SimpleNamespace(save_pretrained=lambda directory: None)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
    args = (workers, tmp_path, model, model, opt, {"mode": "grpo"}, step)
    first = save_progress(*args, 5, None)
    assert save_progress(*args, 5, (step, 5)) == first
    torch.rand(10)
    second = save_progress(*args, 8, (step, 5))
    expected = torch.rand(5)
    assert training_state(first)["next_attempt"] == 5
    state = training_state(second)
    assert state["next_attempt"] == 8 and state["step"] == step
    workers.restore(state, opt)
    assert torch.equal(torch.rand(5), expected)


@pytest.mark.parametrize("policy,count", [("none", 0), ("edges", 28), ("attention-edges", 124)])
def test_qwen_precision_selection(policy, count):
    names = [f"layers.{i}.{kind}.{proj}_proj" for i in range(28)
             for kind, projections in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
             for proj in projections]
    kept = {n for n in names if keep_bf16_projection(n, 28, policy)}
    assert len(kept) == count
    assert "layers.2.mlp.gate_proj" not in kept
    if policy != "none":
        assert {"layers.1.mlp.up_proj", "layers.26.mlp.down_proj"} <= kept
        with pytest.raises(ValueError):
            keep_bf16_projection(names[0], 4, policy)


@pytest.mark.parametrize("family", ["Qwen2Tokenizer", "OtherTokenizer"])
def test_tokenizer_keeps_native_regex(tmp_path, monkeypatch, family):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": family}))
    factory = SimpleNamespace(from_pretrained=lambda path, **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory))
    options = load_qwen_tokenizer(tmp_path)
    assert options.pop("local_files_only")
    assert options == ({"fix_mistral_regex": False} if family == "Qwen2Tokenizer" else {})
